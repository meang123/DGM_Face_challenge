"""(bad ckpt x w) grid: 조합별 생성 -> 평가 -> avg-rank(Total)로 정렬해 best 선정.

대회 'Total = 4지표 순위 평균(낮을수록 좋음)'을 로컬 프록시(FID/KID/IS/recall)로 흉내내
best (bad, w) 조합을 고른다. 그 best 로 STEP 7-2(대량 생성 + 큐레이션)를 진행.

사용 (RunPod, 비정렬):
  EXP=saved_info/latent_flow/celebvhq_256_latent/noalign_layersync
  python run_grid.py --exp $EXP \
    --ref /workspace/Dataset_conference/nonalignment \
    --main model_60.pth --bads model_4.pth model_8.pth --ws 1.0 1.1 1.25 \
    --ref_cache noalign_ref --n 2000 --batch 200
이미 생성된 조합 폴더(이미지 수 충족)는 건너뛰므로 중단 후 재실행해도 이어집니다.
"""
import argparse
import itertools
import json
import math
import os
import subprocess


def generate(exp, main_ckpt, bad_ckpt, w, n, batch, outdir, seed, method, steps):
    cmd = [
        "python", "generate_autoguidance.py",
        "--exp_dir", exp,
        "--main_ckpt", main_ckpt,
        "--bad_ckpt", bad_ckpt,
        "--w", str(w),
        "--n", str(n), "--batch", str(batch),
        "--outdir", outdir, "--seed", str(seed),
        "--method", method, "--steps", str(steps),
    ]
    subprocess.run(cmd, check=True)


def _count(d):
    exts = (".png", ".jpg", ".jpeg", ".webp")
    return sum(1 for f in os.listdir(d) if f.lower().endswith(exts)) if os.path.isdir(d) else 0


def main():
    ap = argparse.ArgumentParser("autoguidance (bad x w) grid")
    ap.add_argument("--exp", required=True, help="config.yaml + 체크포인트가 있는 학습 디렉토리")
    ap.add_argument("--ref", required=True, help="레퍼런스(비정렬 256) 폴더")
    ap.add_argument("--ref_cache", default="noalign_ref",
                    help="eval 레퍼런스 캐시 키(비정렬). ref 이미지 수로 자동 분기되어 정렬 캐시와 "
                         "안 섞이지만 명시적으로 비정렬 키를 쓰는 게 안전")
    ap.add_argument("--main", default="model_60.pth", help="메인(최종 EMA) 파일명(비정렬 run)")
    ap.add_argument("--bads", nargs="+", default=["model_4.pth", "model_8.pth"],
                    help="autoguidance bad 후보(비정렬 run 의 이른 체크포인트 = main 의 ~1/15)")
    ap.add_argument("--ws", nargs="+", type=float, default=[1.5, 2.0, 2.5, 3.0])
    ap.add_argument("--n", type=int, default=2000, help="조합당 생성 장수")
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--outroot", default="out/grid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", default="dopri5", help="dopri5(품질) 또는 euler(속도, --steps와 함께)")
    ap.add_argument("--steps", type=int, default=50)
    a = ap.parse_args()

    from eval_metrics import evaluate

    os.makedirs(a.outroot, exist_ok=True)
    main_ckpt = os.path.join(a.exp, a.main)
    assert os.path.exists(main_ckpt), f"메인 체크포인트 없음: {main_ckpt}"

    rows = []
    for bad, w in itertools.product(a.bads, a.ws):
        tag = "{}_w{}".format(bad.replace(".pth", ""), w)
        outdir = os.path.join(a.outroot, tag)
        if _count(outdir) >= a.n:
            print(f"[skip gen] {tag} (이미 {a.n}장 존재)")
        else:
            print(f"[generate] {tag}")
            generate(a.exp, main_ckpt, os.path.join(a.exp, bad), w,
                     a.n, a.batch, outdir, a.seed, a.method, a.steps)
        res = evaluate(outdir, a.ref, ref_cache=a.ref_cache)
        res.update({"bad": bad, "w": w, "tag": tag})
        rows.append(res)
        print("  ", tag, {k: round(v, 4) for k, v in res.items() if isinstance(v, float)})

    # 대회 Total = FID↓, IS↑, KID↓, TopPR↑ 의 순위 평균(낮을수록 좋음).
    # TopPR 이 모든 조합에 있으면 그걸로, 없으면(top-pr 미설치) recall 프록시로 대체.
    has_toppr = all(isinstance(r.get("TopPR"), float) and not math.isnan(r["TopPR"]) for r in rows)
    div_key = "TopPR" if has_toppr else "recall"
    if not has_toppr:
        print("\n[경고] TopPR 미계산 -> 다양성은 recall 프록시로 랭킹. 정식 TopPR 원하면 'pip install top-pr' 후 재실행.")
    for key, lower_better in [("FID", True), ("KID", True), ("IS", False), (div_key, False)]:
        order = sorted(rows, key=lambda r: r[key], reverse=not lower_better)
        for i, r in enumerate(order):
            r.setdefault("_ranks", {})[key] = i + 1
    for r in rows:
        r["Total"] = sum(r["_ranks"].values()) / len(r["_ranks"])
    rows.sort(key=lambda r: r["Total"])

    print("\n=== RANKED (Total 낮을수록 좋음) ===")
    print(f'{"tag":24s} {"Total":>6} | {"FID":>8} {"KID":>9} {"IS":>7} {"TopPR":>6} {"recall":>6}')
    for r in rows:
        tp = r.get("TopPR")
        tp_s = f"{tp:6.3f}" if isinstance(tp, float) else f'{"n/a":>6}'
        print(f'{r["tag"]:24s} {r["Total"]:6.2f} | {r["FID"]:8.3f} {r["KID"]:9.5f} '
              f'{r["IS"]:7.3f} {tp_s} {r["recall"]:6.3f}')
    print(f'(랭킹 다양성 지표: {div_key})')
    with open(os.path.join(a.outroot, "grid_results.json"), "w") as f:
        json.dump(rows, f, indent=2, default=str)
    print("\nBEST:", rows[0]["tag"], "-> 이걸로 STEP 7-2(대량 생성 + 큐레이션) 진행")


if __name__ == "__main__":
    main()
