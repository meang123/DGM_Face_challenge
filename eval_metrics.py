"""생성 이미지 vs 레퍼런스(CelebV-HQ aligned-256) 로컬 프록시 평가.

대회는 리더보드 제출형(FID/IS/KID/TopPR 점수가 제출 후 나옴)이라, (bad x w) grid 를
로컬에서 고르기 위한 프록시로 사용한다. torch-fidelity 한 번 호출로:
  - FID  (낮을수록↑)   frechet_inception_distance
  - KID  (낮을수록↑)   kernel_inception_distance_mean
  - IS   (높을수록↑)   inception_score_mean
  - precision / recall (높을수록↑)  -> recall 을 TopPR(다양성) 프록시로 사용
레퍼런스 feature 는 cache 되어 grid 반복 시 재계산하지 않는다.
주의: 절대값은 표본 크기에 따라 편향되므로 '조합 간 상대 비교'용이다. 최종 점수는 리더보드로.

사용:
  pip install torch-fidelity
  python eval_metrics.py --gen out/smoke_w2.0 \
    --ref /workspace/Dataset_conference/celebvhq_frames_ffhq_aligned_256
"""
import argparse
import json
import os

IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")


def _count(d):
    return sum(1 for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


def evaluate(gen_dir, ref_dir, ref_cache="celebvhq256_ref", kid_subset=1000, cuda=True):
    import torch_fidelity

    n_gen = _count(gen_dir)
    n_ref = _count(ref_dir)
    # ref 이미지 수를 캐시 키에 포함 -> 정렬(예: 35,576)과 비정렬(예: 35,666) 레퍼런스가
    # 절대 같은 캐시를 공유하지 않음(diagnosis 때 만든 옛 정렬 캐시 오염 자동 차단).
    fid_cache_name = "{}_{}".format(ref_cache, n_ref)
    toppr_ref_cache = "{}_{}_toppr.npy".format(ref_cache, n_ref)
    # KID subset 은 두 집합 크기 이하여야 함 (gen 이 작으면 자동 축소)
    kid_subset = max(2, min(kid_subset, n_gen))
    m = torch_fidelity.calculate_metrics(
        input1=gen_dir,
        input2=ref_dir,
        cuda=cuda,
        isc=True, fid=True, kid=True, prc=True,
        kid_subset_size=kid_subset,
        cache=True, input2_cache_name=fid_cache_name,
        verbose=False,
    )
    res = {
        "FID": float(m["frechet_inception_distance"]),
        "KID": float(m["kernel_inception_distance_mean"]),
        "IS": float(m["inception_score_mean"]),
        "precision": float(m["precision"]),
        "recall": float(m["recall"]),  # top-pr 미설치 시 다양성 프록시로 사용
        "n_gen": n_gen,
    }
    # === 대회 지표 TopPR (Top-P & Top-R F1) — top-pr 설치 시 ===
    try:
        from toppr import compute_toppr

        tp = compute_toppr(gen_dir, ref_dir, device="cuda" if cuda else "cpu",
                           ref_cache=toppr_ref_cache)
        res["TopPR"] = tp["TopPR"]
        res["TopP"] = tp["TopP"]
        res["TopR"] = tp["TopR"]
    except Exception as e:
        res["TopPR"] = None
        print(f"[TopPR skip] {type(e).__name__}: {e}\n"
              f"  -> 'pip install top-pr' 후 재실행하면 정식 TopPR 계산. 지금은 recall 을 다양성 프록시로 사용.")
    return res


def main():
    ap = argparse.ArgumentParser("local proxy eval (FID/KID/IS/precision/recall)")
    ap.add_argument("--gen", required=True, help="생성 이미지 폴더")
    ap.add_argument("--ref", required=True, help="레퍼런스(aligned-256) 폴더")
    ap.add_argument("--ref_cache", default="celebvhq256_ref")
    ap.add_argument("--kid_subset", type=int, default=1000)
    ap.add_argument("--out", default=None, help="(선택) 결과 json 경로")
    a = ap.parse_args()

    res = evaluate(a.gen, a.ref, a.ref_cache, a.kid_subset)
    print(json.dumps(res, indent=2))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
