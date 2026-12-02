# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603135
Link fork GitHub: https://github.com/phamhuynhmk1-png/K5-L2-DAY18-PhamHuynh-2A202603135-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân, GPU NVIDIA RTX 3050 Laptop 4GB (real_only, synth_only, thu1–thu5); Google Colab, GPU T4 (thu6, vì máy 6GB RAM bị hết bộ nhớ khi train imgsz 640)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | Sau rà | Giữ | Chỉnh | Thêm | Xóa |
|---|---|---:|---:|---:|---:|
| test_real (24 ảnh) | 105 car, 26 person | 113 | 10 | 8 | 20 |
| real_train (30 ảnh) | 135 car, 15 person | 142 | 3 | 5 | 32 |

Lỗi nhiều nhất của nhãn YOLO26x là gán nắp capo của chính xe quay phim ở đáy ảnh thành `car`, gặp ở r019, r030 trong tập test và ở hầu hết ảnh train như r045, r047, r050, r053. Tôi xóa toàn bộ các box này vì nếu giữ lại, model sẽ học rằng đáy ảnh luôn có xe. Lỗi thứ hai là người đang đi xe đạp hoặc xe máy bị gán `person` (r014, r018, r031, r033, r034), tôi xóa theo quy tắc nhãn. Ngoài ra có box sai hoặc trùng: r031 gán tấm biển xanh thành `car`, r032 có một box gộp hai xe, r077 có một box đè lên chiếc Prius đã có box. Model cũng bỏ sót người nhỏ hoặc bị che, ví dụ hai người ở giữa r026, người sau cột ở r027 và hai người trên vỉa hè ở r058, nên tôi thêm box cho các trường hợp này.

Trường hợp khó quyết định là r053: phía sau hàng rào có một người rất nhỏ và một xe tải trắng bị cây che gần hết. Tôi giữ xe tải vì phần đầu xe vẫn nhìn rõ và xe tải thuộc lớp `car` theo quy tắc, còn người thì chỉ cao khoảng 20 pixel nên tôi giữ box sát phần nhìn thấy. Ở r028 tôi xóa ba xe ở xa bên trái vì bị che quá nhiều, không xác định được phần nhìn thấy. Một số xe rất nhỏ tôi thêm ở r046, r057, r059, r060 có diện tích dưới 144 pixel vuông nên lệnh `labels` tự bỏ, không ảnh hưởng tập train.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.5 | 61.9 | 29.0 | 85.5 |
| synth_only | 37.5 | 50.8 | 24.2 | 100.0 |

Model chỉ học ảnh mô phỏng đạt 100.0 AP50 trên ảnh mô phỏng nhưng chỉ còn 37.5 trên ảnh thật, tức domain gap là 62.5 điểm. Chỉ 30 ảnh thật (real_only, 45.5) vẫn tốt hơn 448 ảnh mô phỏng, cho thấy dữ liệu đúng môi trường quan trọng hơn số lượng. synth_only có Recall 35.1 nhưng Precision 83.6: model ít khoanh nhầm nhưng bỏ sót khoảng hai phần ba số vật.

Trong `results/synth_only_misses.jpg`, ảnh r028 có gần như toàn bộ hàng xe đỗ sát nhau bên lề bị bỏ sót (khung đỏ), r020 và r032 bị sót nhiều xe nhỏ ở xa. Ở r011, model còn khoanh nhầm nắp capo ở đáy ảnh thành `car` (khung vàng). Đây là một khác biệt rõ giữa hai miền: ảnh thật luôn có nắp capo, vệt phản chiếu trên kính lái, ánh sáng ngược và bóng cây loang lổ, xe đỗ chồng lên nhau. Ảnh CARLA thì sạch, màu đồng đều, vật thể tách bạch, và nhiều ảnh có chiếc xe buýt chắn ngang khung hình, cảnh hầu như không có trong ảnh thật.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tôi không dùng `synth.exclude` hay bộ lọc điều kiện, ảnh mô phỏng được lấy ngẫu nhiên với seed mặc định 0. Mỗi lượt chỉ đổi một yếu tố so với lượt trước, rồi mới kết hợp. Tôi không sửa `scripts/augment.py`.

**thu1 (30 thật + 200 mô phỏng).** Giả thuyết: thêm ảnh mô phỏng giúp model thấy nhiều xe và người hơn, bù cho việc chỉ có 30 ảnh thật. So với real_only, tôi chỉ đổi `synth.count` từ 0 lên 200. AP50 thật tăng từ 45.5 lên 52.0 (+6.5), car lên 69.3 và person lên 34.7. Quyết định: thử một lượng mô phỏng khác để xem số lượng ảnh hưởng thế nào.

**thu2 (30 thật + 100 mô phỏng).** Giả thuyết: ít ảnh mô phỏng hơn có thể giảm ảnh hưởng của domain gap. Đổi `synth.count` từ 200 xuống 100. Kết quả 50.0, kém thu1 2 điểm nhưng vẫn hơn real_only 4.5. Chênh 2 điểm trên 24 ảnh khá nhỏ, có thể do ngẫu nhiên. Quyết định: chuyển sang augmentation và làm từ thu2 theo hướng dẫn để đo riêng tác động của lật ngang.

**thu3 (thu2 + lật ngang, augmentation đơn giản).** Giả thuyết: lật ngang tạo thêm biến thể xe và người đi theo cả hai hướng mà không cần ảnh mới. Thêm `augment.fliplr` = 0.5. AP50 thật tăng lên 56.4 (+6.4 so với thu2), phần lớn nhờ person tăng từ 32.1 lên 44.3, còn car gần như giữ nguyên. Trong `results/thu3_batch.jpg`, chữ "CARLA" trên xe buýt bị ngược, chứng tỏ ảnh đã được lật, và các box người, xe vẫn bám đúng vật sau khi lật. Quyết định: giữ fliplr và thử augmentation nâng cao để tiếp tục cải thiện person.

**thu4 (thu3 + dán người, augmentation nâng cao).** Giả thuyết: tập train thật chỉ có 15 người, nên dán người cắt từ simulator vào bản sao ảnh thật sẽ bù thiếu mẫu person. Thêm `offline` với `copies` 1, `paste_person` 3, `apply_to` "real" (30 bản sao). Kết quả 57.5 (+1.1 so với thu3), person 46.3, Recall tăng từ 59.5 lên 62.6 nhưng Precision giảm từ 73.6 xuống 69.5. Trong `results/thu4_augmented.jpg`, người dán có box đúng vị trí, nhưng có ảnh người đứng giữa làn xe, có ảnh không được dán ai (số người ngẫu nhiên 0–3), và màu người dán chưa khớp ánh sáng nền thật. Có thể đó là lý do Precision giảm. Quyết định: mức tăng quá nhỏ để kết luận chắc, nhưng vẫn giữ và thử kết hợp với 200 ảnh mô phỏng.

**thu5 (thu4 + 200 mô phỏng).** Giả thuyết: 200 ảnh mô phỏng (tốt hơn 100 ở thu1) cộng augmentation của thu4 sẽ cộng dồn lợi ích. Đổi `synth.count` từ 100 lên 200. Kết quả 54.9 (−2.6 so với thu4), person giảm từ 46.3 xuống 39.9. Khi đã có augmentation, thêm ảnh mô phỏng làm tỉ lệ ảnh thật giảm và model nghiêng về kiểu người trong CARLA. Quyết định: giữ 100 ảnh mô phỏng.

**thu6 (thu4 + imgsz 640).** Giả thuyết: phần lớn khung đỏ trong `results/thu4_misses.jpg` là xe nhỏ ở xa, nên phóng ảnh lên 640 sẽ giúp model nhìn rõ hơn. Đổi `imgsz` từ 480 lên 640. Trên máy cá nhân, lượt này bị lỗi hết bộ nhớ ("paging file is too small", "not enough memory") ba lần, nên tôi chạy trên Colab T4 với cùng nhãn (đã đối chiếu hai XML trùng khớp) và cùng cấu hình. Kết quả 63.1 (+5.6 so với thu4), car 74.0, person 52.3, Precision cũng tăng lên 74.6. Trong `results/thu6_misses.jpg`, model đã tìm được nhiều xe ở xa hơn, nhưng vẫn sót các xe rất nhỏ bị che ở mép trái r028 và hàng xe đỗ sát nhau trong r015. Quyết định: chọn thu6 làm cấu hình cuối và dừng thử nghiệm để tránh dò số thêm trên cùng tập test.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.5 | 61.9 | 29.0 | 55.0 | 67.9 | 85.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 37.5 | 50.8 | 24.2 | 35.1 | 83.6 | 100.0 |
| thu6 | 30+100+30 | 400 | 640 | 10 | 63.1 | 74.0 | 52.3 | 64.9 | 74.6 | 99.8 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 57.5 | 68.8 | 46.3 | 62.6 | 69.5 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 56.4 | 68.6 | 44.3 | 59.5 | 73.6 | 100.0 |
| thu5 | 30+200+30 | 400 | 480 | 10 | 54.9 | 69.9 | 39.9 | 60.3 | 75.2 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 52.0 | 69.3 | 34.7 | 57.3 | 73.5 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 50.0 | 67.8 | 32.1 | 55.0 | 70.6 | 98.1 |

Cấu hình đã chọn: **thu6**, gồm 30 ảnh thật, 100 ảnh mô phỏng, lật ngang, dán người vào bản sao ảnh thật và imgsz 640. AP50 trên 24 ảnh thật đạt 63.1, hơn real_only 17.6 điểm (car +12.1, person +23.3). Hai thay đổi có tác động rõ nhất là lật ngang (+6.4 ở thu3) và tăng imgsz lên 640 (+5.6 ở thu6). Thêm ảnh mô phỏng có ích khi chưa augmentation (+6.5 ở thu1), nhưng khi đã augmentation thì 200 ảnh lại kém 100 ảnh (thu5). Dán người chỉ tăng 1.1 điểm, chưa đủ để khẳng định có ích.

Giới hạn của bằng chứng: tôi chọn cấu hình trên cùng 24 ảnh test_real sau sáu lượt thử, nên dễ chọn trúng một cấu hình tình cờ hợp với tập này, và mức tăng trên tập chấm riêng có thể thấp hơn 17.6. Tập test chỉ có 26 người và mỗi lượt chạy một seed, nên các chênh lệch nhỏ như thu4 so với thu3 (+1.1) hoặc thu1 so với thu2 (+2.0) có thể chỉ là nhiễu. Ngoài ra thu6 train trên Colab T4 còn các lượt khác train trên RTX 3050, nên phần tăng của thu6 so với thu4 lẫn cả tác động của imgsz và khác biệt phần cứng.
