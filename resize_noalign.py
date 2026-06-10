import glob, os
from PIL import Image
src = '/workspace/Dataset_conference/celebvhq_frames_512'
dst = '/workspace/Dataset_conference/nonalignment'
os.makedirs(dst, exist_ok=True)
files = sorted(glob.glob(src + '/*.png'))
for i, p in enumerate(files):
    Image.open(p).convert('RGB').resize((256, 256), Image.BICUBIC).save(os.path.join(dst, os.path.basename(p)))
    if i % 5000 == 0:
        print(f'{i}/{len(files)}', flush=True)
print('done', len(files))