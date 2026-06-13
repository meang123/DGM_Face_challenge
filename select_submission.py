"""최종 제출물(sub_joint_qrand.zip) 큐레이션 재현.

생성된 2000장 풀(out/on_w1.05)에서 고정 인덱스(cand_joint_on_quota_rand_idx.json)로
정확히 1000장을 골라 0000.png~0999.png 로 재명명 후 zip 으로 묶는다.

인덱스는 결정적(레퍼런스 InceptionV3 feature 에 kmeans(k=100) 군집-quota + 군집내 random,
seed 0 으로 1회 산출해 동결)이므로 같은 풀에 대해 항상 동일한 1000장을 선택한다.
-> 큐레이션 단계는 완전 재현된다.

사용:
  python select_submission.py --pool out/on_w1.05 --out sub_joint_qrand
"""
import argparse
import json
import os
import shutil
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="out/on_w1.05", help="생성된 2000장 풀 폴더")
    ap.add_argument("--idx", default="cand_joint_on_quota_rand_idx.json")
    ap.add_argument("--out", default="sub_joint_qrand", help="출력 폴더(+ .zip)")
    a = ap.parse_args()

    idx = json.load(open(a.idx))["idx_sorted"]
    assert len(idx) == 1000, f"인덱스가 1000개가 아님: {len(idx)}"

    files = sorted(f for f in os.listdir(a.pool) if f.lower().endswith(".png"))
    assert len(files) == 2000, (
        f"풀 이미지 수가 2000이 아님: {len(files)}. 생성 단계(generate_autoguidance.py)를 "
        f"먼저 정확히 수행했는지 확인하라.")

    shutil.rmtree(a.out, ignore_errors=True)
    os.makedirs(a.out)
    for k, i in enumerate(idx):
        shutil.copy2(os.path.join(a.pool, files[i]), os.path.join(a.out, f"{k:04d}.png"))

    zip_path = a.out + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(os.listdir(a.out)):
            z.write(os.path.join(a.out, f), f)
    print(f"wrote {zip_path} ({len(idx)} images) from pool '{a.pool}'")


if __name__ == "__main__":
    main()
