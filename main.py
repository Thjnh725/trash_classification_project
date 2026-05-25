import os
import sys

# Đảm bảo thư mục gốc nằm trong sys.path để import dễ dàng
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from src.create_dataset import create_dataset
    from src.train_knn import run_knn
    from src.train_cnn import run_cnn
    from src.evaluate_model import evaluate_models
except ImportError as e:
    print(f"[LỖI] Không thể import module: {e}")
    print("Vui lòng đảm bảo các file code nằm đúng trong thư mục 'src/'")
    sys.exit(1)

def print_menu():
    print("\n" + "="*20 + " PIPELINE PHÂN LOẠI RÁC THẢI CỐT LÕI " + "="*20)
    print("1. Tiền xử lý dữ liệu ảnh (Đọc, Resize 160x160, Chuẩn hóa Min-Max)")
    print("2. Huấn luyện mô hình truyền thống K-NN (HOG + PCA + Tính khoảng cách Euclidean)")
    print("3. Huấn luyện mô hình học sâu CNN (EfficientNetB3 Transfer Learning)")
    print("4. Đánh giá chi tiết & Xuất biểu đồ so sánh, Confusion Matrix")
    print("5. Chạy TOÀN BỘ luồng dự án tự động (Từ bước 1 đến bước 4)")
    print("0. Thoát chương trình")
    print("="*75)

def main():
    while True:
        print_menu()
        choice = input("Nhập lựa chọn của bạn (0-5): ").strip()
        
        if choice == '1':
            print("\n[THỰC THI] Bắt đầu quá trình xử lý dữ liệu thô...")
            create_dataset()
        elif choice == '2':
            print("\n[THỰC THI] Bắt đầu huấn luyện mô hình K-NN...")
            run_knn()
        elif choice == '3':
            print("\n[THỰC THI] Bắt đầu huấn luyện mạng nơ-ron chập CNN...")
            run_cnn()
        elif choice == '4':
            print("\n[THỰC THI] Đang chạy đánh giá chất lượng phân lớp trên tập Test...")
            evaluate_models()
        elif choice == '5':
            print("\n" + "*"*20 + " KÍCH HOẠT CHẠY TỰ ĐỘNG TOÀN BỘ DỰ ÁN " + "*"*20)
            print("\n--- BƯỚC 1: TIỀN XỬ LÝ DỮ LIỆU ---")
            create_dataset()
            print("\n--- BƯỚC 2: HUẤN LUYỆN MÔ HÌNH K-NN ---")
            run_knn()
            print("\n--- BƯỚC 3: HUẤN LUYỆN MÔ HÌNH CNN ---")
            run_cnn()
            print("\n--- BƯỚC 4: ĐÁNH GIÁ VÀ XUẤT BÁO CÁO TRỰC QUAN ---")
            evaluate_models()
            print("\n[HOÀN THÀNH] Luồng chạy tự động kết thúc thành công!")
        elif choice == '0':
            print("\nĐã thoát hệ thống phân loại rác. Chúc nhóm bảo vệ đồ án thuận lợi!")
            break
        else:
            print("\n[CẢNH BÁO] Lựa chọn không hợp lệ, vui lòng nhập lại từ 0 đến 5.")

if __name__ == "__main__":
    main()