# BÁO CÁO DAY 18 – DOMAIN GAP & AUGMENTATION

**Mã số:** 2A202603147  
**Link fork GitHub:** https://github.com/ngtronghung004-droid/K5-L2-DAY18-NguyenTrongHung-2A202603147-DomainGapAugmentation  
**Nơi huấn luyện:** Google Colab – NVIDIA Tesla T4, 15GB VRAM (GPU).

## 1. Dữ liệu và rà soát nhãn

Trước khi tiến hành huấn luyện, tôi sử dụng công cụ offline để kiểm tra lại dữ liệu và đối chiếu nhãn với hình ảnh thực tế. Phạm vi rà soát gồm 30 ảnh thuộc tập `real_train` và 24 ảnh thuộc tập `test_real`.

Kết quả cho thấy, ở tập train có 177 bounding box được giữ nguyên, không có box cần chỉnh sửa hoặc xóa và có 4 box được bổ sung. Ở tập test, có 142 box được giữ nguyên, 1 box được chỉnh sửa, không có box thêm mới hoặc bị xóa. Sau khi rà soát, tập train có 166 đối tượng car và 15 đối tượng person; tập test có 111 car và 32 person.

Một số ảnh được mở để kiểm tra trực tiếp gồm `r063.jpg` trong `real_train` và `r014.jpg` trong `test_real`. Qua quá trình này, tôi nhận thấy vấn đề đáng chú ý nhất là một số đối tượng xuất hiện trên ảnh nhưng chưa được gán bounding box. Những trường hợp khó xử lý thường là vật thể có kích thước nhỏ, nằm xa camera hoặc bị che khuất một phần. Với các trường hợp này, việc xác định chính xác vị trí và phạm vi bounding box cần được cân nhắc kỹ để tránh tạo ra nhãn thiếu chính xác.

## 2. Baseline và đánh giá Domain Gap

**Domain gap (AP50): 62.0 điểm.**

| Baseline | AP50 trên ảnh thật | AP50 car | AP50 person | AP50 trên ảnh synthetic |
|---|---:|---:|---:|---:|
| `real_only` | 51.3 | 59.9 | 42.7 | 83.5 |
| `synth_only` | 33.5 | 37.3 | 29.6 | 95.5 |

Kết quả baseline thể hiện sự khác biệt đáng kể giữa khả năng nhận diện trên dữ liệu mô phỏng và dữ liệu thực tế. Mô hình `synth_only` đạt AP50 95.5 trên ảnh synthetic nhưng chỉ đạt 33.5 trên ảnh thật. Chênh lệch giữa hai miền dữ liệu là 62.0 điểm AP50, cho thấy mô hình chưa chuyển giao tốt những đặc trưng đã học từ ảnh mô phỏng sang môi trường giao thông thực tế.

Trong khi đó, mô hình `real_only` đạt AP50 51.3 trên ảnh thật, cao hơn 17.8 điểm so với `synth_only`. Điều này cho thấy dữ liệu thật có vai trò quan trọng trong việc giúp mô hình thích nghi với miền dữ liệu cần triển khai.

Khi kiểm tra hình ảnh dự đoán và các trường hợp bỏ sót trong `results/synth_only_misses.jpg`, có thể nhận thấy những tình huống khó như xe nhỏ, xe ở xa, đối tượng bị che khuất hoặc xuất hiện trong vùng thiếu sáng. Đây là những trường hợp cần được chú ý khi đánh giá khả năng tổng quát hóa. Nhìn chung, dữ liệu synthetic có thể giúp mô hình học được nhiều mẫu đối tượng, nhưng nếu chỉ sử dụng dữ liệu mô phỏng thì chưa đủ để bảo đảm hiệu quả trên ảnh thực tế.

## 3. Quá trình thử nghiệm và điều chỉnh

Sau khi đánh giá hai baseline, tôi tiến hành bốn thử nghiệm bổ sung nhằm tìm hiểu ảnh hưởng của tỷ lệ dữ liệu synthetic và các phương pháp augmentation. Để kết quả có thể so sánh, các thử nghiệm sử dụng chung 30 ảnh real, 400 iterations, kích thước ảnh `imgsz=480` và `freeze=10`. Dữ liệu synthetic được lấy từ tập ban đầu gồm 448 ảnh. Tôi không bật các bộ lọc `night`, `rain`, `fog`, `min_car`, `min_person` hoặc `exclude`.

**Thử nghiệm thu1 – Kết hợp 200 ảnh synthetic**

Ở thử nghiệm đầu tiên, tôi kết hợp 30 ảnh real với 200 ảnh synthetic và không bổ sung augmentation. Mục đích là đánh giá hiệu quả của việc tăng dữ liệu mô phỏng trong khi vẫn giữ dữ liệu thật làm nền tảng huấn luyện.

Kết quả đạt AP50 66.9 trên ảnh thật, cao hơn baseline `real_only` 15.6 điểm. Đây là kết quả tốt nhất trong các cấu hình đã thử nghiệm, cho thấy việc kết hợp dữ liệu từ hai miền có thể cải thiện đáng kể hiệu quả nhận diện trong thiết lập này.

**Thử nghiệm thu2 – Giảm số lượng synthetic xuống 100 ảnh**

Tiếp theo, tôi giảm số ảnh synthetic từ 200 xuống 100, giữ nguyên các thông số huấn luyện còn lại. Mục tiêu là kiểm tra liệu có thể giảm lượng dữ liệu mô phỏng mà vẫn duy trì hiệu quả của mô hình hay không.

Kết quả AP50 trên ảnh thật đạt 61.0, thấp hơn thu1 5.9 điểm. Như vậy, trong các cấu hình đang xét, việc sử dụng 200 ảnh synthetic cho kết quả tốt hơn so với 100 ảnh khi không bổ sung augmentation.

**Thử nghiệm thu3 – Bổ sung Horizontal Flip**

Ở thu3, tôi giữ 30 ảnh real và 100 ảnh synthetic, đồng thời bổ sung phép lật ngang với `fliplr=0.5`. Mục đích là kiểm tra khả năng cải thiện tính đa dạng của dữ liệu huấn luyện thông qua thay đổi hướng xuất hiện của đối tượng.

AP50 trên ảnh thật đạt 61.2, tăng nhẹ 0.2 điểm so với thu2. Recall tăng từ 53.8 lên 55.9. Kết quả cho thấy Horizontal Flip có cải thiện một số chỉ số, đặc biệt là Recall, nhưng mức tăng AP50 còn hạn chế và chưa vượt được thu1.

**Thử nghiệm thu4 – Kết hợp Horizontal Flip và Mosaic**

Ở thử nghiệm cuối, tôi tiếp tục sử dụng 100 ảnh synthetic, giữ Horizontal Flip và bổ sung Mosaic với `mosaic=1`. Mục tiêu là đánh giá tác động của việc kết hợp hai phương pháp augmentation.

Kết quả AP50 trên ảnh thật đạt 65.3, tăng 4.1 điểm so với thu3. Riêng AP50 của lớp person tăng từ 57.2 lên 63.2. Tuy nhiên, Recall giảm từ 55.9 xuống 53.1, cho thấy việc cải thiện AP50 không đồng nghĩa với việc mọi chỉ số đều tăng.

Tôi kiểm tra thêm `results/thu4_batch.jpg` và `results/thu4_misses.jpg` để quan sát dữ liệu sau biến đổi và các trường hợp mô hình còn bỏ sót. Theo cấu hình của lab, Mosaic được tắt ở giai đoạn cuối thông qua `close_mosaic`. Kết quả thu4 cho thấy augmentation có thể cải thiện hiệu quả nhận diện, nhưng cần đánh giá đồng thời nhiều chỉ số thay vì chỉ dựa vào AP50.

## 4. Tổng hợp kết quả và kết luận

| Thử nghiệm | Real | Synthetic | Offline copies | Iterations | imgsz | freeze | AP50 thật | AP50 car | AP50 person | Recall | Precision | AP50 synth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `real_only` | 30 | 0 | 0 | 400 | 480 | 10 | 51.3 | 59.9 | 42.7 | 54.5 | 74.3 | 83.5 |
| `synth_only` | 0 | 448 | 0 | 400 | 480 | 10 | 33.5 | 37.3 | 29.6 | 24.5 | 83.3 | 95.5 |
| `thu1` | 30 | 200 | 0 | 400 | 480 | 10 | 66.9 | 70.1 | 63.8 | 55.2 | 77.5 | 100.0 |
| `thu4` | 30 | 100 | 0 | 400 | 480 | 10 | 65.3 | 67.5 | 63.2 | 53.1 | 74.5 | 100.0 |
| `thu3` | 30 | 100 | 0 | 400 | 480 | 10 | 61.2 | 65.3 | 57.2 | 55.9 | 76.9 | 99.8 |
| `thu2` | 30 | 100 | 0 | 400 | 480 | 10 | 61.0 | 65.6 | 56.4 | 53.8 | 73.3 | 100.0 |

Trong các cấu hình đã thực hiện, `thu1` đạt kết quả tốt nhất với AP50 trên ảnh thật là 66.9, cao hơn baseline `real_only` 15.6 điểm. Thu4 cũng cho kết quả khá tốt với AP50 65.3, cho thấy việc kết hợp Horizontal Flip và Mosaic có tiềm năng cải thiện hiệu quả mô hình ngay cả khi sử dụng ít ảnh synthetic hơn.

Từ các thử nghiệm, tôi nhận thấy việc kết hợp dữ liệu thật và dữ liệu mô phỏng mang lại kết quả tốt hơn so với chỉ sử dụng dữ liệu synthetic trong bài toán này. Tuy nhiên, không phải cứ bổ sung augmentation là tất cả chỉ số đều tăng. Thu3 cải thiện Recall nhưng AP50 chỉ tăng nhẹ, trong khi thu4 cải thiện AP50 nhưng Recall giảm. Vì vậy, việc lựa chọn cấu hình cần căn cứ vào mục tiêu đánh giá và nhiều chỉ số khác nhau.

Cuối cùng, kết quả hiện tại vẫn có giới hạn do tập `test_real` chỉ gồm 24 ảnh. Đây là cơ sở để so sánh các cấu hình trong phạm vi bài thực hành, chưa đủ để khẳng định mô hình hoạt động ổn định trong mọi điều kiện giao thông thực tế. Cần đánh giá thêm trên tập dữ liệu thực tế độc lập và đa dạng hơn trước khi đưa ra kết luận về khả năng triển khai.
