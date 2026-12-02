# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603189
Link fork GitHub: https://github.com/hoanghaidang1233/K5-L2-Lab-Day18-HoangHaiDang-2A202603189-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): máy cá nhân, CPU

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | Box sau rà | Giữ | Chỉnh | Thêm | Xóa |
|---|---|---:|---:|---:|---:|
| test_real (24 ảnh) | 105 car, 35 person | 137 | 0 | 3 | 6 |
| real_train (30 ảnh) | 139 car, 15 person | 148 | 0 | 6 | 29 |

Lỗi gán sẵn phổ biến nhất là YOLO26x coi nắp capo của chính xe quay (dải sáng ở đáy ảnh, khoảng y 268–300) là `car`. Ở tập train có 28 box kiểu này trên 16 ảnh, ví dụ `r047`, `r050`, `r058`, `r069`, và tôi xóa hết vì đó không phải vật thể ngoài đường. Ở tập test, lần rà đầu tôi bỏ sót hai box capo ở `r019` và `r030`. Tôi phát hiện khi soát lại `results/synth_only_misses.jpg` (box đỏ nằm sát đáy ảnh), sau đó xóa rồi chạy lại `labels` và cả sáu lượt train để mọi kết quả dùng chung một bộ nhãn. Nhãn gán sẵn còn hay bỏ sót người nhỏ hoặc người đứng trong bóng tối, nên tôi đã thêm `person` ở `r021` (người đứng trong bóng cây bên phải), `r027` (hai người cạnh cột đèn), `r058` và `r069`. Ở test, ngoài hai box capo, tôi xóa thêm bốn box `car` không hợp lệ: `r024` là box đặt lên cột biển báo ở mép phải, không có xe; `r027` chỉ là một mẩu xe rộng 7 px ở mép trái; `r030` và `r034` là xe ở rất xa, có cạnh ngắn dưới 12 px (10×19 và 19×9 px), nằm dưới ngưỡng gán nhãn khoảng 12×12. Trường hợp khó quyết định nhất là `r058`. Model gán một box `person` chỉ bao nửa dưới của một người đứng sau cột đèn. Tôi phân vân giữa việc giữ box nửa người theo đúng phần nhìn thấy và việc vẽ lại box cả người. Cuối cùng tôi vẽ lại box từ đầu đến chân vì phần thân trên vẫn nhìn thấy được, đồng thời thêm ba người đứng cạnh trên vỉa hè, nên lệnh `labels` tính trường hợp này là một lần xóa cộng một lần thêm chứ không phải "chỉnh".

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 61.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 60.2 | 59.9 | 60.6 | 94.2 |
| synth_only | 35.7 | 42.5 | 28.9 | 97.0 |

Model chỉ học từ 448 ảnh CARLA đạt 97.0 AP50 trên ảnh mô phỏng nhưng chỉ còn 35.7 trên 24 ảnh thật, nên gap là 61.3 điểm. Recall trên ảnh thật chỉ 27.9% trong khi precision vẫn 88.6%: model hiếm khi báo sai nhưng bỏ sót phần lớn vật thể, và lớp `person` (28.9) tụt mạnh hơn `car` (42.5). Trong `results/synth_only_misses.jpg`, ảnh `r026` cho thấy rõ điều này: hàng ô tô con đỗ xa ở bên trái, chỉ cao khoảng 10–20 px, bị bỏ sót gần như toàn bộ, chiếc bán tải trắng đỗ sát mép phải (bị cắt khung) cũng bị bỏ sót, và người đứng cạnh cột bên trái cũng không được phát hiện. Ở `r020`, chỉ hai xe gần nhất được tìm thấy, còn dãy xe nhỏ dọc đường và người đứng trên vỉa hè đều bị bỏ sót. Khác biệt chính giữa hai miền thấy rõ trong `results/synth_only_batch.jpg`: ảnh CARLA thường có một người cỡ lớn đứng giữa khung hình cạnh chiếc xe buýt, nền sạch, ánh sáng đêm, mưa hoặc mặt đường ướt, còn ảnh thật ban ngày lại đầy xe nhỏ ở xa, bóng cây đổ, ngược sáng, vết nứt trên kính chắn gió và nắp capo ở đáy ảnh. Model học từ vật thể lớn và rõ nét nên không nhận ra được vật thể nhỏ, tối màu hay bị che một phần trong ảnh thật.

## 3. Quá trình thử nghiệm

Cả bốn lượt đều giữ `iterations` 400, `imgsz` 480, `freeze` 10, seed 0 và 30 ảnh thật (`real: 1`), để mỗi lượt chỉ khác lượt trước một yếu tố. Ảnh mô phỏng được lấy ngẫu nhiên theo seed từ 448 ảnh CARLA, không lọc theo đêm, mưa hay sương mù và không dùng `synth_exclude`.

**thu1 – trộn 200 ảnh mô phỏng.** Giả thuyết: thêm ảnh mô phỏng sẽ cho model nhiều ví dụ `person` hơn (tập train thật chỉ có 15 người) và kéo AP50 thật lên trên `real_only`. Kết quả: AP50 thật 58.7, thấp hơn `real_only` 1.5 điểm. `car` tăng từ 59.9 lên 65.9 nhưng `person` giảm từ 60.6 xuống 51.4, còn AP50 synth gần như tuyệt đối (99.8). Khi ảnh mô phỏng chiếm 200/230 ảnh, model nghiêng hẳn về kiểu người lớn và rõ nét của CARLA. Quyết định: giảm lượng ảnh mô phỏng để ảnh thật chiếm tỉ lệ lớn hơn.

**thu2 – trộn 100 ảnh mô phỏng.** Giả thuyết: với 100 ảnh mô phỏng, ảnh thật chiếm 23% thay vì 13%, nên `person` sẽ không bị kéo xuống nữa mà `car` vẫn giữ được lợi ích. Kết quả: AP50 thật 63.8 (+3.6 so với `real_only`, +5.1 so với `thu1`). `car` đạt 67.6, `person` trở lại 59.9, precision tăng lên 82.3. Đây là bằng chứng rằng lượng ảnh mô phỏng vừa phải giúp ích, còn quá nhiều thì có hại. Quyết định: giữ 100 ảnh mô phỏng làm nền cho các lượt augmentation.

**thu3 – augmentation đơn giản (`fliplr` 0.5).** Giả thuyết: lật ngang nhân đôi số tư thế và vị trí của vật thể mà không làm hỏng box, vì cảnh đường phố gần như đối xứng trái–phải. Trong `results/thu3_batch.jpg`, box vẫn ôm sát vật thể sau khi lật (ví dụ `r046`, `r059` và các ảnh CARLA `train-s-01-0056`, `train-s-03-0009`). Kết quả: AP50 thật 63.3, gần bằng `thu2` (−0.5). Recall tăng từ 56.4 lên 57.9 nhưng precision giảm từ 82.3 xuống 77.9. Mức chênh này nhỏ hơn độ dao động có thể có trên 24 ảnh, nên tôi kết luận lật ngang trung tính. Quyết định: vẫn giữ `fliplr` vì không có hại, và chuyển sang xử lý thẳng điểm yếu là lớp `person`.

**thu4 – augmentation nâng cao (dán vật thể).** Giả thuyết: `person` yếu vì ảnh thật có ít người. Dán thêm người và ô tô cắt từ simulator với kích thước nhỏ vào bản sao của 30 ảnh thật (`offline`: `copies` 1, `paste_person` 3, `paste_car` 2, `apply_to` "real") sẽ cho thêm ví dụ người nhỏ trên nền thật. Trong `results/thu4_augmented.jpg`, vật được dán đứng đúng trên mặt đường hoặc vỉa hè và có box tương ứng. Tuy vậy, người dán vào thường có màu áo sặc sỡ của CARLA (hàng 1), còn ô tô dán vào hơi mờ như bóng ma (hàng 3), nên vẫn có thể phân biệt được với vật thật. Kết quả: AP50 thật 65.2, cao nhất trong các lượt. `person` tăng lên 62.4 và `car` lên 68.1, recall tăng lên 59.3, còn precision giảm xuống 74.1 vì model báo nhiều box hơn. Quyết định: chọn `thu4`. Nếu có thêm thời gian, bước tiếp theo sẽ là kết hợp `style: "hist"` để màu của vật dán khớp với ảnh thật hơn, và chạy lại với vài seed khác nhau để kiểm tra mức tăng có ổn định không.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 60.2 | 59.9 | 60.6 | 54.3 | 71.7 | 94.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 35.7 | 42.5 | 28.9 | 27.9 | 88.6 | 97.0 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 65.2 | 68.1 | 62.4 | 59.3 | 74.1 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 63.8 | 67.6 | 59.9 | 56.4 | 82.3 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 63.3 | 67.6 | 59.1 | 57.9 | 77.9 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 58.7 | 65.9 | 51.4 | 50.0 | 78.7 | 99.8 |

Cấu hình đã chọn: **thu4** (30 ảnh thật + 100 ảnh mô phỏng + 30 bản sao ảnh thật được dán người và ô tô từ simulator, `fliplr` 0.5). AP50 trên 24 ảnh thật là 65.2, cao hơn `real_only` (60.2) **+5.0 điểm**. Mức tăng có ở cả hai lớp: `car` +8.2 và `person` +1.8. Kết luận rút ra: ảnh mô phỏng giúp ích khi được trộn với lượng vừa phải (100 ảnh tốt hơn 200 ảnh 5.1 điểm), và dán vật thể mô phỏng lên nền ảnh thật có hiệu quả hơn so với thêm nguyên ảnh mô phỏng, vì cách này giữ được nền, ánh sáng và kích thước vật của miền thật. Giới hạn của bằng chứng: tôi chọn cấu hình bằng chính 24 ảnh thật dùng để so sánh, gồm 105 car và chỉ 35 person, nên con số 65.2 có thiên lệch lạc quan. Mỗi lượt chỉ chạy với một seed, và chênh lệch giữa `thu2`, `thu3` và `thu4` chỉ trong khoảng 0.5–1.9 điểm, có thể nằm trong độ dao động do cách chọn ảnh và do huấn luyện. Precision của `thu4` cũng thấp hơn `thu2` 8 điểm, nên nếu ứng dụng cần ít báo nhầm thì `thu2` có thể là lựa chọn an toàn hơn. Cần một tập ảnh thật riêng, chưa dùng để chọn cấu hình (như tập chấm của Coach), và nhiều seed hơn mới khẳng định được mức cải thiện này.
