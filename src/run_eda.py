import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

from src.config import PROCESSED_DIR, REPORTS_DIR, CATEGORIES

def run_eda():
    print("=" * 60)
    print("PHAN TICH DU LIEU KHAM PHA (EDA)")
    print("=" * 60)

    y_labels_path = os.path.join(PROCESSED_DIR, "y_labels.npy")
    if not os.path.exists(y_labels_path):
        print(f"[LOI] Khong tim thay {y_labels_path}. Vui long chay Tien xu ly du lieu (create_dataset.py) truoc.")
        return

    y = np.load(y_labels_path)
    
    # Đếm số lượng mẫu của mỗi class
    counts = Counter(y)
    
    # Sắp xếp theo thứ tự của CATEGORIES
    class_indices = list(range(len(CATEGORIES)))
    class_counts = [counts.get(i, 0) for i in class_indices]

    print("\n[THONG KE] Phan bo cac lop (Class Distribution):")
    for i, count in zip(class_indices, class_counts):
        print(f"  {CATEGORIES[i]:<12}: {count} mau")

    # Vẽ biểu đồ Bar Chart
    plt.figure(figsize=(10, 6))
    sns.barplot(x=CATEGORIES, y=class_counts, palette="viridis")
    plt.title("Phan bo so luong mau theo tung loai rac thai (Class Distribution)", fontsize=14)
    plt.xlabel("Loai rac thai", fontsize=12)
    plt.ylabel("So luong mau", fontsize=12)
    plt.xticks(rotation=45)
    
    # Thêm text số lượng lên đầu mỗi cột
    for i, count in enumerate(class_counts):
        plt.text(i, count + max(class_counts)*0.01, str(count), ha='center', fontsize=11)

    plt.tight_layout()
    
    os.makedirs(REPORTS_DIR, exist_ok=True)
    save_path = os.path.join(REPORTS_DIR, "class_distribution_eda.png")
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"\n[HOAN THANH] Da luu bieu do phan bo du lieu tai: {save_path}")

if __name__ == "__main__":
    run_eda()
