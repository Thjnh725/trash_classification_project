import os
import sys

# Đảm bảo thư mục gốc nằm trong sys.path để import dễ dàng
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from src.create_dataset import create_dataset
    from src.run_eda import run_eda
    from src.train_knn_basic import run_knn_basic
    from src.train_knn_advanced import run_knn
    from src.evaluate_model import evaluate_models
except ImportError as e:
    print(f"[LỖI] Không thể import module: {e}")
    print("Vui lòng đảm bảo các file code nằm đúng trong thư mục 'src/'")
    sys.exit(1)

def print_menu():
    print("\n" + "="*20 + " PIPELINE PHÂN LOẠI RÁC THẢI CỐT LÕI " + "="*20)
    print("1. Tiền xử lý dữ liệu ảnh (Đọc, Resize, Chuẩn hóa, Chia Train/Val/Test)")
    print("2. Phân tích dữ liệu khám phá (EDA - Đánh giá mất cân bằng)")
    print("3. Huấn luyện mô hình KNN Cơ Bản (HOG + PCA)")
    print("4. Huấn luyện mô hình KNN Nâng Cao (MobileNetV3 + PCA)")
    print("5. Đánh giá chi tiết & Xuất biểu đồ so sánh, Confusion Matrix")
    print("6. Chạy TOÀN BỘ luồng dự án tự động (Từ bước 1 đến bước 5)")
    print("0. Thoát chương trình")
    print("="*77)

def main():
    while True:
        print_menu()
        choice = input("Nhập lựa chọn của bạn (0-6): ").strip()
        
        if choice == '1':
            print("\n[THỰC THI] Bắt đầu quá trình xử lý dữ liệu thô...")
            create_dataset()
        elif choice == '2':
            print("\n[THỰC THI] Chạy phân tích dữ liệu khám phá (EDA)...")
            run_eda()
        elif choice == '3':
            print("\n[THỰC THI] Bắt đầu huấn luyện mô hình KNN Cơ Bản (HOG)...")
            run_knn_basic()
        elif choice == '4':
            print("\n[THỰC THI] Bắt đầu huấn luyện mô hình KNN Nâng Cao (MobileNetV3)...")
            run_knn()
        elif choice == '5':
            print("\n[THỰC THI] Đang chạy đánh giá chất lượng phân lớp trên tập Test...")
            evaluate_models()
        elif choice == '6':
            print("\n" + "*"*20 + " KÍCH HOẠT CHẠY TỰ ĐỘNG TOÀN BỘ DỰ ÁN " + "*"*20)
            print("\n--- BƯỚC 1: TIỀN XỬ LÝ DỮ LIỆU ---")
            create_dataset()
            print("\n--- BƯỚC 2: EDA ---")
            run_eda()
            print("\n--- BƯỚC 3: HUẤN LUYỆN MÔ HÌNH KNN CƠ BẢN ---")
            run_knn_basic()
            print("\n--- BƯỚC 4: HUẤN LUYỆN MÔ HÌNH KNN NÂNG CAO ---")
            run_knn()
            print("\n--- BƯỚC 5: ĐÁNH GIÁ VÀ XUẤT BÁO CÁO TRỰC QUAN ---")
            evaluate_models()
            print("\n[HOÀN THÀNH] Luồng chạy tự động kết thúc thành công!")
        elif choice == '0':
            print("\nĐã thoát hệ thống phân loại rác. Chúc nhóm bảo vệ đồ án thuận lợi!")
            break
        else:
            print("\n[CẢNH BÁO] Lựa chọn không hợp lệ, vui lòng nhập lại từ 0 đến 6.")

if __name__ == "__main__":
    main()