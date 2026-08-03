# Đồ án tốt nghiệp - Trịnh Nguyễn Xuân Huy
Tên đề tài:
Nghiên cứu ứng dụng Học tăng cường đa tác tử trong điều hướng và tránh va chạm
cho phương tiện tự hành tại nút giao thông

Sinh viên : Trịnh Nguyễn Xuân Huy — MSSV: 2251172375
GVHD      : TS. Lê Nguyễn Tuấn Thành
Trường    : Đại học Thủy Lợi — 2026


## 1. Mô tả dự án

Dự án xây dựng hệ thống mô phỏng điều phối phương tiện tự hành tại nút giao thông
không có đèn tín hiệu bằng NetLogo, kết hợp thuật toán Shared-policy Double DQN
và cơ chế Safety Shield để hỗ trợ điều hướng và tránh va chạm.


## 2. Thành phần chính

- Code_banfinal_fix1.nlogo : mô hình mô phỏng NetLogo chính.
- checkpoints/             : mô hình đã huấn luyện (Q-network, Target network, Replay Memory).
- results/                 : các file CSV kết quả thực nghiệm (12 kịch bản).


## 3. Yêu cầu phần mềm

- NetLogo 6.3.0 (bắt buộc đúng phiên bản):
  https://ccl.northwestern.edu/netlogo/download.shtml
- Python 3.9 hoặc 3.10
- Cài thư viện Python: pip install -r requirements.txt

Lưu ý: Phải dùng đúng NetLogo 6.3.0. Các phiên bản khác không tương thích
        với Python Extension [py] được dùng trong dự án.


## 4. Cách chạy mô phỏng

Bước 1: Mở file Code_banfinal.nlogo bằng NetLogo 6.3.0.

Bước 2: Chọn cấu hình mô phỏng trên giao diện:
        - driving-policy  = "Double Deep Q-Network" hoặc "Greedy"
        - traffic-scenario = "Low (4 cars)" / "Medium (6 cars)" / "High (8 cars)"
        - shield-enabled? = ON hoặc OFF
        - marl-mode       = "eval" nếu chạy đánh giá

Bước 3: Bấm Setup để khởi tạo môi trường.

Bước 4: Nạp mô hình đã huấn luyện (CHỈ khi dùng Double Deep Q-Network):
        - Bấm nút "Load Weights" trên giao diện NetLogo.
        - Hệ thống sẽ tự động nạp trọng số từ thư mục checkpoints/:
            checkpoints/dqn_q_network.weights.h5
            checkpoints/dqn_q_hat_network.weights.h5
            checkpoints/dqn_replay_memory.pkl
        - Chờ đến khi console NetLogo hiển thị: "Weights loaded successfully"
          thì mới tiến hành bước tiếp theo.

        Lưu ý: Bắt buộc nạp weights trước khi nhấn Go. Nếu bỏ qua bước này,
                mạng sẽ chạy với tham số ngẫu nhiên, kết quả không phản ánh
                mô hình đã huấn luyện trong báo cáo.

Bước 5: Bấm Go để chạy mô phỏng.


## 5. Cách tái lập thực nghiệm (BehaviorSpace)

12 kịch bản thực nghiệm đã được nhúng sẵn vào file .nlogo.
Vào: NetLogo → Tools → BehaviorSpace → chọn experiment → Run

Các kịch bản thực nghiệm chính gồm:
- 3 mức mật độ  : 4, 6, 8 xe
- 2 chính sách  : Greedy và Double Deep Q-Network
- 2 trạng thái  : Safety Shield ON và OFF
Tổng cộng 12 kịch bản.


## 6. Ghi chú
- Báo cáo sử dụng kết quả từ phiên bản Code_banfinal.nlogo.
  Không dùng các file .nlogo khác trong thư mục.
- Không thay đổi logic reward, Safety Shield hoặc thuật toán nếu muốn
  tái lập đúng kết quả trong báo cáo.
- Khi tắt Shield, một lớp ràng buộc vật lý tối thiểu vẫn hoạt động
  để đảm bảo tính toàn vẹn mô phỏng — đây là thiết kế có chủ ý.