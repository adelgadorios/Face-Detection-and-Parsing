import os
import torch
import argparse
import numpy as np
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image

class EvalDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        
        # Ensure classes are sorted to maintain consistent indexing
        self.image_paths = sorted([os.path.join(root_dir, x) for x in os.listdir(root_dir) if x.endswith('.jpg')])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)

        with open(self.image_paths[idx].replace('.jpg','.txt'), 'r') as fp:
            ann = [[float(y) for y in x.rstrip().split(',')] for x in fp.readlines()]
        ann = np.asarray(ann)

        return img, ann

def get_iou(a, b):
    x1, y1, w1, h1 = a
    x2, y2, w2, h2 = b

    x1_, y1_ = x1+w1/2.0, y1+h1/2.0
    x1 -= w1/2.0
    y1 -= h1/2.0

    x2_, y2_ = x2+w2/2.0, y2+h2/2.0
    x2 -= w2/2.0
    y2 -= h2/2.0

    xi = max(x1,x2)
    xi_ = min(x1_,x2_)
    yi = max(y1,y2)
    yi_ = min(y1_,y2_)

    if xi > xi_ or yi > yi_:
        return 0.0
    i = (xi_-xi)*(yi_-yi)
    u = (x1_-x1)*(y1_-y1) + (x2_-x2)*(y2_-y2)
    return i/(u-i)


def main():
    parser = argparse.ArgumentParser(description="Evaluate student model submissions.")
    parser.add_argument("--test_data", type=str, required=True, help="Path to the test dataset folder.")
    parser.add_argument("--model_file", type=str, required=True, help="Path to the student's .pt file.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Standard preprocessing
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    # 1. Load Data
    if not os.path.exists(args.test_data):
        print(f"Error: Test data path '{args.test_data}' not found.")
        return
    
    dataset = EvalDataset(args.test_data, transform=transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    # 2. Load Model (TorchScript)
    if not os.path.exists(args.model_file):
        print(f"Error: Model file '{args.model_file}' not found.")
        return

    try:
        model = torch.jit.load(args.model_file, map_location=device)
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 3. Evaluate
    correct = 0
    total = 0

    tp = 0
    fp = 0
    fn = 0
    kpt_acc = 0
    kpt_total = 0
    with torch.no_grad():
        for imgs, dets in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)

            dets = dets[0].numpy()
            outputs = outputs[0].numpy()

            local_tp = 0
            for d in dets:
                acc = 0
                biou = 0
                flag = False
                for o in outputs:
                    iou = get_iou(d[:4], o[:4])
                    if iou >= 0.5:
                        flag = True
                        acctmp = 0
                        d_eye = np.sqrt((d[4]-d[6])**2 + (d[5]-d[7])**2)
                        for i in range(5):
                            dist = np.sqrt((d[4+i*2]-o[4+i*2])**2 + (d[5+i*2]-o[5+i*2])**2) / d_eye
                            if dist < 0.1:
                                acctmp += 1
                        if acctmp > acc:
                            acc = acctmp
                            biou = iou
                if flag:
                    tp += 1
                    local_tp += 1
                    kpt_acc += acc
                    kpt_total += 5
                else:
                    fn += 1
            if local_tp > len(outputs):
                tp -= local_tp-len(outputs)
                local_tp = len(outputs)
            fp += len(outputs)-local_tp

    precision = tp/(tp+fp)
    recall = tp/(tp+fn)
    fscore = (2*precision*recall)/(precision+recall)
    acc = kpt_acc / kpt_total

    print(fscore, acc)

if __name__ == "__main__":
    main()
