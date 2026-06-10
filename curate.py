"""대량 풀 -> 1,000장 큐레이션 -> submission.zip.

목표: 대회 Total = (FID, IS, KID, TopPR) 4지표의 '순위 평균'(낮을수록 좋음).
따라서 1,000장은 "가장 전형적인" 샘플이 아니라, **레퍼런스 분포(평균·공분산/커널
모멘트)를 가장 잘 재현하는 부분집합**이어야 한다. FID/KID/TopPR 는 모두 '분포 일치'
지표이고, IS 는 '확신 × 주변 다양성'이라 단순 전형도(typicality) 선택은 공분산·커버리지를
무너뜨려 오히려 네 지표를 모두 악화시킬 수 있다.

selection 모드 (InceptionV3 2048-d feature 위에서 동작):
  - herding  : (권장) greedy kernel-herding 으로 MMD(=KID)를 최소화. KID 직접 최적화 +
               FID 동반 개선 + 커버리지 보존(TopPR). kernel=poly(KID 네이티브) 또는 linear.
  - cluster  : 레퍼런스를 k-means 로 군집화 후, 각 군집의 실제 비율대로 풀에서 비례 샘플링.
               공분산/커버리지(Σ, recall)를 명시적으로 맞춰 가장 안전하게 FID/TopPR 개선.
  - balanced : (기존) 오프-매니폴드 아웃라이어 keep_frac 만큼 제거 후 무작위. 가벼운 정화용.
  - typical  : (기존) 가장 전형적인 n (FID 일부 ↓ 가능하나 다양성/커버리지 ↓ → 비권장 단독사용).
  - random   : (기존) 무작위 n.

여러 모드/파라미터로 만들어 eval_metrics.py(또는 리더보드)로 비교 후 best 를 제출하라.
중요: feature 추출기·전처리를 **대회 채점기와 동일하게** 맞춰야 로컬 selection 이 리더보드로
전이된다(기본 toppr.extract_features 는 torchvision InceptionV3 이며 FID 표준 추출기와 다름).
또한 풀은 2만~5만 장으로 크게 만들고, 평가/선택은 **n=1000 기준**으로 하라(소표본 FID 편향).

사용:
  python curate.py --pool out/pool --ref <aligned-256> --mode herding --kernel poly --out sub_herding
  python curate.py --pool out/pool --ref <aligned-256> --mode cluster --k 200 --out sub_cluster
  python eval_metrics.py --gen sub_herding --ref <aligned-256>   # 후보 비교(Total 로 선택)
"""
import argparse
import os
import shutil
import zipfile

import numpy as np

# 무거운 import(torch/InceptionV3)는 feature 추출에만 필요 -> main 에서 lazy 로드.
# selection 로직은 전부 numpy 라 캐시(.npy)만 있으면 GPU 없이도 돌고 단위검증이 쉽다.


# ----------------------------- selection 알고리즘 -----------------------------
def _pairwise_sqdist(A, B, chunk=4096):
    """‖a-b‖² (A: (n,d), B: (m,d)) -> (n,m). 메모리 안전 청크."""
    bn = (B * B).sum(1)
    out = np.empty((A.shape[0], B.shape[0]), np.float32)
    for i in range(0, A.shape[0], chunk):
        a = A[i:i + chunk]
        out[i:i + chunk] = (a * a).sum(1, keepdims=True) - 2.0 * (a @ B.T) + bn[None, :]
    np.maximum(out, 0, out)
    return out


def knn_dist_to_ref(pool_feat, ref_feat, k=3, chunk=2048):
    """각 풀 임베딩의 k번째 최근접 reference 거리 (작을수록 on-manifold/전형적)."""
    ref = ref_feat.astype(np.float32)
    rn = (ref * ref).sum(1)
    out = np.empty(len(pool_feat), np.float32)
    for i in range(0, len(pool_feat), chunk):
        a = pool_feat[i:i + chunk].astype(np.float32)
        d2 = (a * a).sum(1, keepdims=True) - 2.0 * (a @ ref.T) + rn[None, :]
        np.maximum(d2, 0, d2)
        # k번째로 작은 값
        part = np.partition(d2, k - 1, axis=1)[:, k - 1]
        out[i:i + chunk] = np.sqrt(part)
    return out


def herding_select(pool_feat, ref_feat, n, kernel="poly", ref_subset=12000, seed=0,
                   swap_iters=0):
    """Greedy kernel herding: MMD²(S, ref) 를 최소화하는 n개 선택.

    herding update:  x_t = argmax_x [ E_r k(x,r) - (1/t)·Σ_{s∈S} k(x,s) ]
    - kernel="poly": k(a,b)=((a·b)/d + 1)³  (torch-fidelity KID 와 동형) -> KID 직접 최소화.
    - kernel="linear": k(a,b)=a·b           -> 레퍼런스 평균 μ 를 정확히 매칭(FID 주항).
    수렴률 O(1/n) (i.i.d. O(1/√n) 대비) 라 1000장이 무작위보다 분포를 훨씬 잘 닮는다.
    """
    pool = pool_feat.astype(np.float64)
    ref = ref_feat.astype(np.float64)
    P, d = pool.shape
    rng = np.random.default_rng(seed)
    assert P >= n, f"풀({P}) < n({n})"
    if kernel not in ("linear", "poly"):
        raise ValueError(kernel)

    # ref_term[i] = E_r k(x_i, r);  sel_term[i] = Σ_{s∈S} k(x_i, s)  (둘 다 점진 갱신)
    if kernel == "linear":
        ref_term = pool @ ref.mean(0)                       # <x, μ_ref>
    else:  # poly: K(a,b)=((a·b)/d+1)³, P×R gram 은 ref 서브샘플로 비용 절감(평균추정 충분)
        rsub = ref if not ref_subset or len(ref) <= ref_subset \
            else ref[rng.choice(len(ref), ref_subset, replace=False)]
        ref_term = np.empty(P)
        for i in range(0, P, 1024):
            ref_term[i:i + 1024] = (((pool[i:i + 1024] @ rsub.T) / d + 1.0) ** 3).mean(1)

    sel_term = np.zeros(P)
    chosen = []
    taken = np.zeros(P, bool)
    for t in range(1, n + 1):
        score = ref_term - sel_term / t
        score[taken] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j); taken[j] = True
        if kernel == "linear":
            sel_term += pool @ pool[j]                       # k(x,x_j)=<x,x_j>
        else:
            sel_term += ((pool @ pool[j]) / d + 1.0) ** 3
    idx = np.array(chosen, dtype=np.int64)

    # (선택) swap local-search: S 의 한 점을 풀의 임의 점과 교체해 MMD² 가 줄면 수락.
    for _ in range(swap_iters):
        idx = _herding_swap_pass(pool, ref, idx, kernel, rng)
    return idx


def _mmd2_to_ref(pool, ref, idx, kernel):
    S = pool[idx]
    if kernel == "linear":
        return float(((S.mean(0) - ref.mean(0)) ** 2).sum())
    d = pool.shape[1]
    kss = (((S @ S.T) / d + 1.0) ** 3).mean()
    ksr = (((S @ ref.T) / d + 1.0) ** 3).mean()
    return float(kss - 2.0 * ksr)  # + krr(상수, 생략)


def _herding_swap_pass(pool, ref, idx, kernel, rng, tries=None):
    cur = _mmd2_to_ref(pool, ref, idx, kernel)
    P = pool.shape[0]
    in_set = set(idx.tolist())
    tries = tries or len(idx)
    idx = idx.copy()
    for _ in range(tries):
        pos = int(rng.integers(len(idx)))
        cand = int(rng.integers(P))
        if cand in in_set:
            continue
        old = idx[pos]; idx[pos] = cand
        new = _mmd2_to_ref(pool, ref, idx, kernel)
        if new < cur:
            cur = new; in_set.discard(old); in_set.add(cand)
        else:
            idx[pos] = old
    return idx


def _kmeans_np(X, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    c = X[rng.choice(len(X), k, replace=False)].copy()
    assign = np.zeros(len(X), np.int64)
    for _ in range(iters):
        d2 = _pairwise_sqdist(X, c)
        new = d2.argmin(1)
        if np.array_equal(new, assign):
            assign = new; break
        assign = new
        for j in range(k):
            m = X[assign == j]
            if len(m):
                c[j] = m.mean(0)
    return c, assign


def cluster_select(pool_feat, ref_feat, n, k=200, seed=0, within="random"):
    """레퍼런스 k-means 군집 비율대로 풀에서 비례 샘플링(커버리지/Σ 보존).

    각 군집에서 quota_c = round(n · ref비율) 만큼 선택. 비율 매칭으로 공분산·support 를 맞춰
    FID↓·TopPR↑(특히 recall)·IS 유지. within="random"(기본): 군집 내 무작위 -> 군집 내부
    스프레드 보존(KID 에 유리). within="typical": 중심에 가까운 순(가벼운 정화, KID 다소 ↑).
    """
    pool = pool_feat.astype(np.float32)
    ref = ref_feat.astype(np.float32)
    P = len(pool)
    rng = np.random.default_rng(seed)
    assert P >= n, f"풀({P}) < n({n})"

    centroids, ref_assign = _kmeans_np(ref, k, seed=seed)
    ref_sizes = np.bincount(ref_assign, minlength=k).astype(np.float64)

    d2 = _pairwise_sqdist(pool, centroids)        # (P, k)
    pool_assign = d2.argmin(1)
    pool_dist = np.sqrt(d2[np.arange(P), pool_assign])

    # 군집별 quota: 실제 비율 비례, 라운딩 잔여는 큰 소수부 우선, 풀 보유량으로 상한.
    avail = np.bincount(pool_assign, minlength=k)
    exact = n * ref_sizes / ref_sizes.sum()
    quota = np.minimum(np.floor(exact).astype(int), avail)
    rem = n - quota.sum()
    frac = exact - np.floor(exact)
    for j in np.argsort(-frac):
        if rem <= 0:
            break
        if quota[j] < avail[j]:
            quota[j] += 1; rem -= 1
    # 그래도 부족하면(빈 군집 多) 여유 있는 군집에서 추가 충당
    if rem > 0:
        spare = np.where(avail - quota > 0)[0]
        order = spare[np.argsort(-(avail - quota)[spare])]
        for j in order:
            take = min(rem, avail[j] - quota[j])
            quota[j] += take; rem -= take
            if rem <= 0:
                break

    chosen = []
    for j in range(k):
        if quota[j] <= 0:
            continue
        members = np.where(pool_assign == j)[0]
        if within == "typical":          # 중심에 가까운 순(가벼운 정화)
            members = members[np.argsort(pool_dist[members])][:quota[j]]
        else:                            # random: 군집 내부 스프레드 보존(KID 유리)
            members = rng.choice(members, quota[j], replace=False)
        chosen.extend(members.tolist())
    chosen = np.array(chosen, dtype=np.int64)
    # 정확히 n 개 보장(혹시 모자라면 남은 풀에서 무작위 보충)
    if len(chosen) < n:
        rest = np.setdiff1d(np.arange(P), chosen, assume_unique=False)
        chosen = np.concatenate([chosen, rng.choice(rest, n - len(chosen), replace=False)])
    return chosen[:n]


# --------------------------------- main ---------------------------------
def main():
    ap = argparse.ArgumentParser("curate pool -> 1000 -> submission.zip")
    ap.add_argument("--pool", required=True, help="대량 생성 풀 폴더")
    ap.add_argument("--ref", required=True, help="레퍼런스(비정렬 256) 폴더")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--mode", default="herding",
                    choices=["herding", "cluster", "balanced", "typical", "random"],
                    help="herding(권장:KID 직접최소화·all-round 최적, --kernel poly) / cluster(FID 안전). "
                         "여러 모드를 만들어 eval_metrics.py 의 Total 로 best 선택")
    ap.add_argument("--kernel", default="poly", choices=["poly", "linear"],
                    help="herding 커널: poly(KID 네이티브, 권장). linear 는 평균만 매칭 -> 풀에 "
                         "아웃라이어 있으면 공분산 폭증으로 FID 악화 가능(비권장)")
    ap.add_argument("--within", default="random", choices=["random", "typical"],
                    help="cluster: 군집 내 선택(random=스프레드 보존 권장 / typical=가벼운 정화)")
    ap.add_argument("--k", type=int, default=200, help="cluster: k-means 군집 수")
    ap.add_argument("--swap_iters", type=int, default=0, help="herding 후 swap local-search 횟수")
    ap.add_argument("--keep_frac", type=float, default=0.7,
                    help="balanced: 전형도 상위 비율만 남기고 무작위")
    ap.add_argument("--out", default="submission", help="선택 이미지 폴더(+ .zip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool_cache", default="pool_feat.npy", help="풀 임베딩 캐시")
    ap.add_argument("--ref_cache", default="noalign_ref_feat.npy",
                    help="비정렬 ref feature 캐시(.npy). 정렬 diagnosis 캐시(toppr_ref_feat.npy)와 "
                         "다른 이름. extract_features 가 행수 불일치 시 자동 재계산하지만 이름도 분리")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ext", default="png", choices=["png", "jpg"], help="출력 이미지 포맷")
    a = ap.parse_args()

    # 재현(제출 검증 0점 방지): selection rng 는 --seed 로 결정적. feature 추출도 결정성 고정.
    # 가장 확실한 보장은 pool_feat.npy / ref 캐시를 제출물에 동봉하는 것(채점 GPU 의 InceptionV3
    # 수치차와 무관하게 동일 selection). 캐시가 없어 재추출하는 경우를 대비해 아래도 켠다.
    import torch
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    from toppr import IMG_EXT, extract_features  # lazy: torch/InceptionV3

    pool_files = sorted(f for f in os.listdir(a.pool) if f.lower().endswith(IMG_EXT))
    P = len(pool_files)
    assert P >= a.n, f"풀이 {a.n}장보다 적음: {P}"

    pool_feat = extract_features(a.pool, a.device, cache=a.pool_cache)   # (P, 2048)
    assert pool_feat.shape[0] == P, "풀 임베딩 수와 파일 수 불일치 (pool_cache 삭제 후 재시도)"
    ref_feat = extract_features(a.ref, a.device, cache=a.ref_cache)

    rng = np.random.default_rng(a.seed)
    if a.mode == "random":
        idx = rng.choice(P, a.n, replace=False)
    elif a.mode == "herding":
        idx = herding_select(pool_feat, ref_feat, a.n, kernel=a.kernel,
                             seed=a.seed, swap_iters=a.swap_iters)
    elif a.mode == "cluster":
        idx = cluster_select(pool_feat, ref_feat, a.n, k=a.k, seed=a.seed, within=a.within)
    else:
        d = knn_dist_to_ref(pool_feat, ref_feat)     # 작을수록 전형적
        order = np.argsort(d)
        if a.mode == "typical":
            idx = order[:a.n]
        else:  # balanced
            keep = order[:max(a.n, int(P * a.keep_frac))]
            idx = rng.choice(keep, a.n, replace=False)

    # 출력 폴더 비우고 평평하게 복사 (정확히 n장, 루트에 직접)
    shutil.rmtree(a.out, ignore_errors=True)
    os.makedirs(a.out)
    for j, i in enumerate(sorted(int(x) for x in idx)):
        src = os.path.join(a.pool, pool_files[i])
        dst = os.path.join(a.out, f"{j:04d}.{a.ext}")
        if a.ext == "png" and pool_files[i].lower().endswith(".png"):
            shutil.copy(src, dst)
        else:  # 포맷 변환(무손실 PNG 권장)
            from PIL import Image
            Image.open(src).convert("RGB").save(dst)

    zip_path = a.out + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for f in sorted(os.listdir(a.out)):
            z.write(os.path.join(a.out, f), arcname=f)

    print(f"[{a.mode}] kernel={a.kernel} k={a.k} seed={a.seed} -> {a.n}장 선택")
    print(f"  폴더: {a.out}/  ({len(os.listdir(a.out))}장)   zip: {zip_path}")
    print(f"  ※ 제출 재현용으로 SEED={a.seed} + {a.pool_cache}(feature 캐시)를 반드시 기록·동봉")
    print(f"  검증: python eval_metrics.py --gen {a.out} --ref {a.ref}")


if __name__ == "__main__":
    main()
