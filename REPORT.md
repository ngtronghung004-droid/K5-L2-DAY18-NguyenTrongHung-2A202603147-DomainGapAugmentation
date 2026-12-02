# Báo cáo Day 18

Mã số: 2A202603147  
Link fork GitHub: https://github.com/ngtronghung004-droid/K5-L2-DAY18-NguyenTrongHung-2A202603147-DomainGapAugmentation  
Nơi train và thiết bị (CPU/GPU): Google Colab – NVIDIA Tesla T4, 15GB VRAM (GPU).

## 1. Dữ liệu và rà nhãn

Tôi đã rà soát 30 ảnh trong tập real_train và 24 ảnh trong tập test_real bằng công cụ offline. Với train, kết quả đối chiếu ghi nhận 177 box giữ nguyên, 0 box chỉnh sửa, 4 box thêm mới và 0 box xóa. Với test, có 142 box giữ nguyên, 1 box chỉnh sửa, 0 box thêm và 0 box xóa. Sau rà soát, train có 166 car và 15 person; test có 111 car và 32 person. Ví dụ ảnh đã mở kiểm tra gồm r063.jpg trong real_train và r014.jpg trong test_real. Lỗi đáng chú ý là nhãn ban đầu còn thiếu một số box nhìn thấy trên ảnh rà soát. Trường hợp khó quyết định là vật thể nhỏ, ở xa hoặc bị che khuất, vì ranh giới box và việc xác định lớp không phải lúc nào cũng rõ ràng.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 62.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.3 | 59.9 | 42.7 | 83.5 |
| synth_only | 33.5 | 37.3 | 29.6 | 95.5 |

Baseline synth_only đạt AP50 95.5 trên ảnh mô phỏng nhưng chỉ đạt 33.5 trên ảnh thật, tạo ra domain gap 62.0 điểm. Điều này cho thấy mô hình học tốt trên miền synthetic nhưng khả năng tổng quát hóa sang ảnh đường thật còn hạn chế. Khi quan sát results/synth_only_misses.jpg, có thể thấy các trường hợp khó như xe nhỏ, ở xa, bị che khuất hoặc nằm trong vùng tối. Một khác biệt đáng chú ý là ảnh mô phỏng thường có điều kiện hình ảnh và bối cảnh được kiểm soát hơn, trong khi ảnh thật có nhiều biến thiên về ánh sáng, độ rõ và che khuất.

## 3. Quá trình thử nghiệm

Tôi thực hiện bốn thử nghiệm mới, giữ cố định 30 ảnh real, 400 iterations, imgsz 480 và freeze 10 để so sánh ảnh hưởng của số lượng synthetic và augmentation. Tôi không đặt bộ lọc night, rain, fog, min_car, min_person hoặc exclude; các lượt trộn sử dụng số lượng synthetic được chỉ định trong từng cấu hình, lấy từ tập 448 ảnh ban đầu.

Ở thu1, giả thuyết là bổ sung 200 ảnh synthetic sẽ giúp mô hình học thêm biến thiên mà vẫn giữ dữ liệu thật làm nền. Cấu hình dùng 30 ảnh real và 200 ảnh synthetic, không augmentation, đạt AP50 thật 66.9. Kết quả tốt hơn real_only 15.6 điểm nên tôi giữ đây làm cấu hình tham chiếu tốt nhất.

Ở thu2, tôi giảm số ảnh synthetic từ 200 xuống 100 để kiểm tra liệu ít ảnh mô phỏng hơn có giữ được hiệu quả hay không. AP50 thật đạt 61.0, thấp hơn thu1 5.9 điểm, nên số lượng 100 ảnh chưa cho kết quả tốt bằng 200 ảnh trong thiết lập này.

Ở thu3, tôi giữ 100 ảnh synthetic và thêm horizontal flip với fliplr 0.5. Giả thuyết là lật ngang giúp mô hình bớt phụ thuộc vào hướng xuất hiện của vật thể. AP50 thật đạt 61.2, tăng 0.2 điểm so với thu2; recall tăng từ 53.8 lên 55.9. Tôi ghi nhận cải thiện nhỏ nhưng chưa đủ để vượt thu1.

Ở thu4, tôi giữ cấu hình thu3 và thêm Mosaic với mosaic 1 để kiểm tra augmentation nâng cao. AP50 thật đạt 65.3, tăng 4.1 điểm so với thu3; AP50 person tăng từ 57.2 lên 63.2. Recall giảm từ 55.9 xuống 53.1, vì vậy Mosaic cải thiện AP50 nhưng không cải thiện mọi chỉ số. Tôi kiểm tra results/thu4_batch.jpg và results/thu4_misses.jpg để quan sát ảnh biến đổi, box và các trường hợp mô hình còn bỏ sót. Mosaic được tự động tắt ở giai đoạn cuối theo thiết lập close_mosaic của lab.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.3 | 59.9 | 42.7 | 54.5 | 74.3 | 83.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.5 | 37.3 | 29.6 | 24.5 | 83.3 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 66.9 | 70.1 | 63.8 | 55.2 | 77.5 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 65.3 | 67.5 | 63.2 | 53.1 | 74.5 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 61.2 | 65.3 | 57.2 | 55.9 | 76.9 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 61.0 | 65.6 | 56.4 | 53.8 | 73.3 | 100.0 |

Tôi chọn thu1 làm cấu hình tốt nhất trong các thử nghiệm đã chạy vì đạt AP50 trên ảnh thật 66.9, cao hơn real_only 15.6 điểm. Kết quả cho thấy việc kết hợp dữ liệu thật với 200 ảnh mô phỏng có hiệu quả rõ rệt trong thiết lập này. Tuy nhiên, việc đánh giá và chọn cấu hình vẫn có giới hạn vì tập test_real chỉ gồm 24 ảnh, nên kết quả có thể chưa đại diện đầy đủ cho các điều kiện giao thông và ánh sáng ngoài thực tế. Cần kiểm tra thêm trên tập ảnh thật độc lập lớn hơn trước khi kết luận mô hình có khả năng tổng quát hóa tốt.
