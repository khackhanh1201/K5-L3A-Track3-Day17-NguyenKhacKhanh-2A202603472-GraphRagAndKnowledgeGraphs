# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Khắc Khánh · **MSSV:** 2A202603472 · **Provider / model:** `LLM_PROVIDER=openai` (OpenRouter), `MODEL_STRONG=nvidia/nemotron-3-ultra-550b-a55b:free`, `MODEL_FAST=nvidia/nemotron-3.5-super-vl:free`

## 0. Đọc repo (mục 0.1)

1. **Công bằng:** mọi hệ thống gọi LLM qua cùng một hàm `llm.chat()` (cùng client, cùng model, cùng `max_tokens`) và cùng sinh câu trả lời bằng `flat_rag.generate()` với chung `ANSWER_SYSTEM`; chỉ *ngữ cảnh* khác nhau, nên chênh lệch accuracy đến từ cách truy hồi/tổ chức tri thức chứ không từ prompt. Cache theo hash nội dung (`out/cache/llm_cache.jsonl`) làm các lần chạy lại cho cùng kết quả, và cache hit phát lại latency gốc nên latency vẫn so sánh được. **Token song song:** mỗi thread có bộ đếm `Usage` riêng (`threading.local`); `llm.imap()` reset bộ đếm khi worker bắt đầu và khi xong thì `_merge()` cộng vào bộ đếm của thread gọi (có `_lock`), nên token của các worker được cộng vào tổng của tác vụ cha (ví dụ chi phí index của `compile_wiki`/`graph_build`).
2. **Metadata** (front-matter của mỗi file): `url, title, section, prev, next, links, symbols`, rồi đến nội dung markdown; `slug` lấy từ tên file. `next` dùng cho cạnh `NEXT` (Part 5) và được `tool_follow_links` liệt kê (Part 3); `prev` được lưu nhưng không phần nào dùng tới. `links` dùng cho `follow_links` (Part 3) và cạnh `LINKS_TO` (Part 5). `symbols` dùng cho cạnh `MENTIONS`/`MEMBER_OF` (Part 5), từ đó cho `RELATED` và seed của GraphRAG (Part 6).
3. **Loại câu hỏi** (25 câu): `single_hop` 13, `multi_hop` 4, `cross_component` 3, `aggregation` 2, `conflict` 1, `unanswerable` 2. Dự đoán trước khi chạy: flat RAG sẽ thua ở `conflict` (q11: top-k dễ chỉ lấy một phía), `cross_component` và `multi_hop` (cần gom thông tin từ hai trang mà một lần truy hồi top-6 có thể bỏ sót trang thứ hai); thắng hoặc hoà ở `single_hop`.

## 1. Khám phá corpus

110 trang, 443.612 ký tự (TB 4.033, trung vị 2.836). Số trang theo section: `timeline-js` 24, `timeline-react` 21, `examples` 13, `features` 12, `installing` 10, `basics` 8, `best-practices` 7, `integrations` 6, `about` 5, `graph-nexus` 3, `site` 1.

| Chỉ số | Giá trị |
|---|---|
| Dài nhất / ngắn nhất | `timeline-js-api` 41.246 ký tự, `timeline-react-api` 34.757 / `examples-teammessages` 105 (5 trang ngắn nhất đều thuộc `examples`, TB 574) |
| Cặp gần trùng (Jaccard shingle 5 từ, ngưỡng 0,3 / 0,5 / 0,7) | 20 / 16 / 7; ở ngưỡng 0,5 có 15/16 cặp là `timeline-js-*` ↔ `timeline-react-*` (cao nhất `handling-time` 0,98) |
| Top symbol (số trang) | `Chart.load` 12, `Chart.layout` 10, `Chart.foreground` 8; 266 symbol, 76/110 trang không có symbol |
| Độ phân tán (số trang chứa từ khoá) | `export` 27, `map mode` 16, `pdf` 12 (6 section), `webgl` 12 |
| Liên kết | TB 3,2 link/trang (bị kéo lên bởi trang mục lục `graph-nexus`, 73 link); 24 trang không có link |

**Nhận xét:**

- **Trùng lặp JS/React:** 15/16 cặp gần trùng là bản sao giữa `timeline-js` và `timeline-react`; hai bản có điểm BM25 gần như ngang nhau nên cùng lọt top-k, chiếm chỗ của tài liệu khác và có thể khiến mô hình trộn cú pháp hai framework.
- **Thông tin phân mảnh và mâu thuẫn:** `pdf` nằm trên 12 trang thuộc 6 section, nên truy hồi một lần với top-k nhỏ khó gom đủ. Ở `q11`, `features-pdf-export` nói PDF export không cần cài thêm gì, còn `about-security`, `integrations-third-party-libraries`, `installing-upgrading` đều nói cần PDFKit; top-6 của `fixed` chỉ có phía "cần PDFKit" và thiếu hẳn `features-pdf-export`, nên ngữ cảnh đưa cho LLM chỉ có một phía (kiểm chứng câu trả lời ở mục 7); `heading` lấy đủ 3/3 trang gold nhưng `pdf-export` chỉ ở hạng 6.
- **Độ dài mất cân đối:** 2 trang API timeline chiếm ~17% dung lượng (và là một cặp gần trùng, 0,74), trong khi `examples` TB 574 ký tự. Với chunk cố định, trang API bị cắt thành hàng chục chunk mất ngữ cảnh class/method, còn trang `examples` thành chunk ít tín hiệu.

## 2. Chunking, BM25, flat RAG

Chỉ đo retrieval (BM25, k = 6 như `flat_rag.answer`, không gọi LLM) trên 23 câu có gold. 22/23 câu lấy được cùng số trang gold (chỉ `q11` khác); bảng dưới là `q11`, hai câu khác biệt rõ về thứ hạng, và tổng.

| Câu | Loại | `fixed` | `heading` |
|---|---|---|---|
| q09 | cross_component | 1/2 gold, gold đầu ở hạng 2 | 1/2, hạng 1 |
| q10 | cross_component | 1/2, hạng 3 | 1/2, hạng 1 |
| q11 | conflict | 2/3 (thiếu `pdf-export`) | 3/3 |
| **Tổng: có ≥ 1 gold trong top-6** | | 23/23 | 23/23 |
| **Gold-page recall TB** | | 0,92 | 0,93 |
| **Chunk hạng 1 thuộc trang gold** | | 17/23 | 21/23 |
| **MRR** | | 0,86 | 0,95 |
| **Số chunk / trung vị độ dài** | | 499 / 1.200 ký tự | 808 / 386 ký tự |

**Nhận xét:** Recall gần như bằng nhau (0,92 so với 0,93), nhưng `heading` xếp hạng tốt hơn rõ (MRR 0,95 so với 0,86; 21/23 so với 17/23 câu có chunk gold ở hạng 1), nhiều khả năng vì chunk theo section ngắn hơn (trung vị 386 so với 1.200 ký tự) nên từ khoá không bị loãng bởi nội dung khác trong cùng cửa sổ. Khác biệt về recall chỉ xuất hiện ở `q11`. Ở `q09`/`q10` (cross_component) cả hai đều thiếu 1/2 trang gold: top-6 dồn vào thành phần có từ khoá nổi trội hơn, và với `heading` ở `q09` có 3/6 chỗ bị trang chỉ mục `graph-nexus-api` chiếm (breadcrumb "Nexus API Index > Combo/Chart") vì trang này chứa tên của gần như mọi API.

**Vì sao breadcrumb và tokenizer giúp BM25?**

- **Breadcrumb** đưa tên trang và tên mục vào chính văn bản chunk, nên chunk ngắn vẫn khớp được từ khoá chủ đề: ở `q10`, `heading` xếp "3D View > Limitations" hạng 1, ở `q09` là "Map Mode > Special behaviour" và "Map Mode > Switching to map mode", trong khi hạng 1 của `fixed` ở cả hai câu là `examples#0`.
- **Tokenizer** tách dấu chấm và camelCase: `GraphNexus.webGLSupport()` → `graphnexus.webglsupport, graphnexus, webglsupport, graph, nexus, web, gl, support`. Nhờ vậy BM25 khớp chính xác khi câu hỏi nêu đúng tên symbol, đồng thời khớp được câu hỏi diễn đạt tự nhiên như "WebGL support".

## 3. Agentic loop

`max_steps = 4`, judge = `MODEL_FAST`, chạy trên cả 25 câu (cùng cache với benchmark). Lời gọi / token = tổng các lời gọi LLM cho một câu (judge + generate); ctx = token ngữ cảnh đưa cho generator.

| Câu | Số bước | Chuỗi hành động | Dừng vì | Agentic: lời gọi / token / ctx | Flat: lời gọi / token / ctx |
|---|---|---|---|---|---|
| q01 (single_hop, dừng ngay bước 1) | 1 | answer | judge: sufficient | 2 / 1.007 / 266 | 1 / 613 / 451 |
| q07 (aggregation, phải đi thêm bước) | 2 | open_page(`features-graph-centrality`) → answer | judge: sufficient | 3 / 4.311 / 1.779 | 1 / 1.182 / 1.271 |
| (phải `follow_links`) | — | không xuất hiện trên cả 25 câu | — | — | — |
| q24 (unanswerable) | 2 | search → search (lần 2 không thêm gì) | kẹt (không có bằng chứng mới) | 3 / 2.767 / 680 | 1 / 936 / 816 |
| q25 (unanswerable) | 1 | search("Svelte"), không thêm gì | kẹt | 2 / 1.325 / 395 | 1 / 856 / 670 |

Trên 25 câu: 22 câu dừng ngay ở bước 1 (judge báo đủ), q07 đi thêm một bước `open_page`, q24/q25 dừng vì kẹt; judge **không lần nào** chọn `follow_links`. Agentic luôn tốn ≥ 2 lời gọi (flat: 1), tổng token gấp ~1,4–3,6 lần flat.

**Nhận xét:** Lợi ích của vòng lặp thấy rõ nhất ở q07: flat trả lời "The documentation does not cover this" vì top-6 chỉ có đoạn đầu của trang centrality, còn agentic mở cả trang (`open_page`) rồi liệt kê đúng PageRank/betweenness dùng hướng cạnh. Ở câu unanswerable, judge cứ đề xuất search lại cho tới khi kẹt (q24: 3 lời gọi, ~3 lần token của flat) trong khi flat cũng từ chối đúng, nên chi phí thêm không đổi được gì. Điểm yếu là judge quá dễ tin: 22/25 câu dừng ngay ở bước 1, kể cả **q11**, nơi judge báo `sufficient = true` chỉ với hai trang phía "cần PDFKit" và câu trả lời ("Yes, PDF export requires PDFKit…") chọn một phía, bỏ qua `features-pdf-export`. "Đủ" theo judge không đồng nghĩa với "đầy đủ và đúng"; với câu dạng "X có cần Y không", nên buộc judge tìm thêm một nguồn xác nhận như `JUDGE_SYSTEM` đã gợi ý. `follow_links` không được dùng một phần vì `tool_search` ban đầu (k = 4) thường đã trả về đúng trang chính.

## 4. Compiled wiki

`MODEL_FAST` ghi chú 110 trang, `MODEL_STRONG` biên dịch 22 trang chủ đề; 16 trang `timeline-react-*` được nhận diện là bản sao của `timeline-js-*`.

- **Mâu thuẫn PDF** (trang chủ đề `export`, trích nguyên văn):
  - `CONFLICT: PDF export requires no external dependencies [graph-nexus-features-pdf-export] vs Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins [graph-nexus-about-security].`
  - `CONFLICT: Graph Nexus PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries] vs PDF export requires no external dependencies [graph-nexus-features-pdf-export].`

  Kiểm tra trên trang gốc: đúng. `features-pdf-export.md` dòng 20 viết trình ghi PDF có sẵn, không cần cài gì; `about-security.md` dòng 27 nói phải import PDFKit; `integrations-third-party-libraries.md` dòng 25 nói PDF export dùng PDFKit; thêm `installing-upgrading.md` dòng 74–75 coi `pdfkit.standalone.js` là "Required for PDF export". Nhờ vậy ở q11 chỉ `wiki` nêu được mâu thuẫn (xem mục 7).
- **Tổng cộng 22 dòng `CONFLICT:`.** Ngoài PDF có vài mâu thuẫn thật khác: Leaflet "phải tải vào trang trước" (`basics-map-mode`) so với "có sẵn trong package" (`site`); bắt buộc làm rối mã (`best-practices-obfuscation-requirements`) so với không cần (`timeline-js-obfuscation-requirements`); alpha feature có/không được hỗ trợ. Nhưng cũng có mâu thuẫn giả: 4 dòng ở `graph-analysis` chỉ là hai cách diễn đạt cùng một định nghĩa centrality (`examples-centrality` so với trang tài liệu), 2 dòng so danh sách layout của hai trang ví dụ khác nhau. Bộ biên dịch nghiêng về báo thừa hơn bỏ sót.
- **Chi phí index wiki** (`out/index_costs.json`): 132 lời gọi (110 fast + 22 strong), 178.682 token vào / 42.251 token ra, 267 s thời gian gọi LLM; 0,35 USD *quy đổi* theo giá `PRICE_*` (thực tế 0 USD vì dùng Gemini free tier).

## 5. Knowledge graph

Đồ thị đầy đủ: **656 node, 2.368 cạnh** (chỉ lớp deterministic + derived: 398 node, 1.398 cạnh).

| Loại node | Số | | Quan hệ | Lớp | Số |
|---|---|---|---|---|---|
| Symbol | 266 | | MENTIONS | deterministic | 434 |
| Page | 110 | | LINKS_TO | deterministic | 347 |
| Option | 90 | | MEMBER_OF | deterministic | 256 |
| Feature | 53 | | IN_SECTION | deterministic | 110 |
| Value | 34 | | NEXT | deterministic | 95 |
| Library | 26 | | CONFIGURED_BY | llm | 124 |
| Method | 23 | | PART_OF | llm | 72 |
| Component | 16 | | REQUIRES | llm | 63 |
| Section / Object | 11 / 11 | | DEFAULT_IS | llm | 38 |
| Event | 10 | | INCOMPATIBLE_WITH / ALTERNATIVE_TO / IGNORES / REPLACED_BY | llm | 8 / 7 / 6 / 5 |
| Mode | 6 | | MENTIONED_IN / RELATED | derived | 467 / 336 |

- **Triple bị loại:** 9/332 (2,7%): sai ontology 1 (0,3%, quan hệ `IGNS` gõ sai), sai evidence 3 (0,9%), head trùng tail 5 (1,5%, ví dụ `GraphNexus.info() -[CONFIGURED_BY]-> GraphNexus.info()`). Cả 3 ca "sai evidence" đều là loại oan: trích dẫn như `"focus booleandefault: true"` có trên trang API nhưng ở dạng bảng markdown, nên không khớp chuỗi.
- **3 triple hữu ích:** `scale wrapping -[INCOMPATIBLE_WITH]-> time series charts` ("if scale wrapping is applied, time series charts will be hidden"); `WebGL -[ALTERNATIVE_TO]-> canvas` ("an alternative rendering method to HTML5 Canvas"); `Scale Localization -[DEFAULT_IS]-> US English format`. Đây đúng là các ràng buộc/giá trị mặc định mà chunk retrieval dễ bỏ sót.
- **1 triple sai lọt lưới:** `chart.layout -[REQUIRES]-> Promise` (trang `best-practices-asynchronous-javascript`). Trích dẫn có thật ("These methods return a Promise…") nên qua được `evidence_ok`, nhưng quan hệ sai: `chart.layout` *trả về* một Promise chứ không *cần* Promise. Bộ lọc chỉ kiểm tra trích dẫn có trên trang và quan hệ thuộc ontology, không kiểm tra trích dẫn có thực sự đỡ quan hệ đó hay không.

## 6. GraphRAG

Đo retrieval (không gọi LLM) trên đồ thị đầy đủ, 23 câu có gold.

- **q11:** seed gồm thực thể `pdf export`, `library`, `nexus` (khớp nhãn) và 3 trang BM25 (`third-party-libraries`, `about-security`, `basics-architecture`). Subgraph 157 node / 406 cạnh. 6 trang được chọn: `third-party-libraries`, `about-security`, `basics-architecture`, `integrations-vue-reference`, `graph-nexus`, `integrations-angular-reference`; **thiếu `features-pdf-export`** (2/3 gold), trong khi top-6 của flat (`heading`) có đủ 3/3 (`pdf-export` ở hạng 6). Lớp LLM thêm nhiều cạnh `MENTIONED_IN`/`RELATED` khiến các trang reference Vue/Angular (nhắc nhiều thư viện) được trích dẫn nhiều hơn trang PDF Export. Trên đồ thị chỉ có lớp deterministic + derived, graph lại lấy đủ 3/3 và xếp `pdf-export` hạng 1 (qua cạnh `LINKS_TO` từ `third-party-libraries`): thêm lớp LLM không tự động làm subgraph tốt hơn.
- **Bỏ hub cut-off** (`HUB_DEGREE` = ∞): subgraph trung bình tăng từ 184 lên 351 node (tối đa 363 → 590) và từ 477 lên 893 cạnh; q11 từ 157 lên 234 node. Gold-page recall không đổi (0,96) và độ dài ngữ cảnh gần như không đổi (~2.570 token), vì `textualize` đã chặn ở `MAX_FACTS = 40`, `MAX_PAGES = 6`. Tác dụng chính của cut-off là giữ subgraph nhỏ gần một nửa và không để các hub (`api-signatures` bậc 180, `basics-combos` 109, `basics-map-mode` 104, `graph-nexus-api` 88) kéo vào hàng trăm node không liên quan.
- **Xếp hạng trang:** nếu chỉ xếp theo số fact trích dẫn (như docstring), recall trên đồ thị deterministic chỉ 0,82 vì hub được trích dẫn nhiều nhất; cộng thêm điểm BM25 của chunk tốt nhất (cả hai chuẩn hoá về 0..1) nâng lên 0,96 (flat `heading`: 0,93).

## 7. Benchmark

Bảng chính từ `out/benchmark.md` (25 câu × 6 hệ thống, 0 lỗi; generator và judge = `gemini-3.5-flash-lite`, judge agentic = `gemini-flash-lite-latest`, chạy ngày 2026-12-01):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 24% | 0% | 5,15 | 1,0 | 41 / 76 | 0,0008 | 0 |
| flat | 94% | 93% | 3,05 | 1,0 | 1057 / 63 | 0,0027 | 0 |
| agentic | 98% | 92% | 7,11 | 2,1 | 1788 / 96 | 0,0023 | 0 |
| wiki | 80% | 100% | 10,51 | 1,0 | 1929 / 52 | 0,0044 | 0 |
| graph | 82% | 96% | 3,17 | 1,0 | 2861 / 50 | 0,0062 | 0 |
| hybrid | 84% | 96% | 2,67 | 1,0 | 2893 / 50 | 0,0063 | 0 |

Accuracy theo loại câu:

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 0% | 50% | **100%** | **100%** | 50% | 50% |
| conflict (n=1) | 0% | 50% | 50% | **100%** | 50% | 50% |
| cross_component (n=3) | 17% | **100%** | **100%** | 50% | 83% | **100%** |
| multi_hop (n=4) | 38% | **100%** | **100%** | **100%** | 75% | 75% |
| single_hop (n=13) | 23% | **100%** | **100%** | 73% | 88% | 88% |
| unanswerable (n=2) | 50% | **100%** | **100%** | **100%** | **100%** | **100%** |

*Cột latency là thời gian thực của cả lượt, gồm cả thời gian chờ khi bị giới hạn tốc độ (429) của free tier; thời gian gọi LLM thật (`llm_seconds`) trung bình chỉ 1,1–2,1 s/câu cho mọi hệ thống (flat 1,60; agentic 2,13; wiki 1,14; graph 1,52; hybrid 1,75), nên không dùng cột latency để so tốc độ.*

1. **Hệ thống thắng theo loại câu.** Agentic cao nhất tổng thể (98%) và thắng hoặc hoà ở mọi loại trừ `conflict`; ở `aggregation`, **q07** cho thấy lý do: flat trả lời "The documentation does not cover this" vì top-6 chỉ có đoạn đầu trang centrality, còn agentic `open_page` cả trang và liệt kê đúng PageRank/betweenness dùng hướng cạnh. **Wiki** là hệ thống duy nhất thắng `conflict`: ở **q11** nó nêu cả hai phía ("PDF export requires no external dependencies [features-pdf-export]" và "requires importing PDFKit [about-security]") nhờ dòng `CONFLICT:` đã biên dịch sẵn, trong khi flat/agentic/graph/hybrid đều chỉ nói "Yes, requires PDFKit" (0,5). Ngược lại wiki thua ở `single_hop` (73%) và `cross_component` (50%): **q14** wiki trả lời "does not cover this" vì trang chủ đề timeline-migration không giữ chi tiết "React áp dụng y hệt JS". Graph/hybrid không thắng loại nào; hybrid hoà flat ở `cross_component` (100%). Với `unanswerable`, mọi hệ thống có retrieval đều từ chối đúng.
2. **Recall có giải thích được accuracy không?** Chỉ một phần. Wiki có recall cao nhất (100%) nhưng accuracy thấp thứ hai (80%), vì "trang được trích dẫn" trong wiki là nguồn của các facts đã tóm tắt, mà tóm tắt làm rơi chi tiết (q04, q14 điểm 0 dù recall = 1). Graph/hybrid recall 96% (hơn flat 93%) nhưng accuracy thấp hơn 10–12 điểm: ở **q07, q13, q17** graph có đủ trang gold mà vẫn trả lời "The documentation does not cover this", vì `textualize` chỉ gắn *một* chunk BM25 tốt nhất cho mỗi trang và 40 dòng fact chiếm phần lớn ngữ cảnh (~2.570 token), nên đoạn chứa câu trả lời bị bỏ ra ngoài. Chiều ngược lại cũng có: flat và agentic đạt điểm 1 ở q09, q10, q18 với recall 0,5, vì một trang gold đã đủ để trả lời (ví dụ q10: trang 3D View nêu luôn "map mode is always 2D").
3. **Điểm hoà vốn.** Cách tính: hoà vốn = chi phí index một lần / (chi phí mỗi câu của flat − chi phí mỗi câu của hệ thống dùng index). Wiki tốn 132 lời gọi (0,349 USD quy đổi), graph 110 lời gọi (0,510 USD). Nhưng mỗi câu của wiki (0,0044 USD) và graph/hybrid (0,0062–0,0063 USD) còn **đắt hơn** flat (0,0027 USD), vì ngữ cảnh dài gấp 2–3 lần (1.885 và ~2.590 token so với 962). Hiệu số âm nên **không bao giờ hoà vốn** về token; chỉ riêng chi phí index của wiki đã bằng ~127 câu hỏi flat, của graph ~186 câu. Wiki/graph chỉ "đáng tiền" nếu mang lại độ chính xác mà flat không có, điều này trên corpus này chỉ xảy ra ở loại `conflict` (1 câu, wiki).
4. **Kiểm tra tay 5 câu:** đồng ý với judge **5/5** (q02/graph 1, q25/flat 1, q15/agentic 1, q14/wiki 0, q11/agentic 0,5). Thiên lệch có thể có khi judge cùng model với generator: tự ưu tiên câu trả lời của chính mình (cùng cách diễn đạt), ưu tiên câu dài và có nhiều trích dẫn (Zheng et al. 2023; Panickssery et al. 2024). 5 câu kiểm tra đều ngắn và rõ ràng, nên chưa đủ để loại trừ các thiên lệch này ở những câu trả lời dài/mơ hồ hơn.

**Độ tin cậy thống kê** (bootstrap 1.000 lần trên 25 câu, hiệu accuracy so với flat): agentic +4 pp [0; +12], wiki −14 pp [−30; +2], hybrid −10 pp [−22; 0] đều chứa 0, tức chưa đủ bằng chứng là khác flat; graph −12 pp [−24; −2] và closed_book −70 pp [−82; −56] là kém hơn flat có ý nghĩa. Bonus "graph thắng có lý do" **không đạt**: trên nhóm `multi_hop + cross_component + conflict` (8 câu) graph 75% và hybrid 81% so với flat 94%.

**Giới hạn:** 25 câu, chỉ 1 lần chạy (mỗi loại hiếm chỉ 1–4 câu, ví dụ `conflict` n = 1); judge cùng model với generator; model nhỏ (flash-lite) nên judge agentic quá dễ tin; chi phí USD là **quy đổi** theo giá `PRICE_*` mặc định (Sonnet/Haiku), không phải số tiền thật (Gemini free tier = 0 USD), nhưng tỉ lệ giữa các hệ thống vẫn đúng vì cùng tính theo token; latency bị nhiễu bởi giới hạn tốc độ; wiki/graph được index bằng `gemini-3.5-flash-lite`, cùng model với generator; Checkpoint 3 và mục 3 dùng cùng cache với benchmark.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG với chunk theo heading làm mặc định, nâng lên agentic cho câu khó**, và chạy **compiled wiki như một bước lint định kỳ** chứ không làm kênh trả lời chính."*

Flat (`heading` chunk + BM25) đạt 94% với 1 lời gọi và chi phí thấp nhất trong các hệ thống có retrieval; agentic thêm 4 pp (98%, chênh lệch chưa có ý nghĩa thống kê) với chi phí token gấp ~1,7 lần, đáng dùng cho câu cần đọc cả trang (q07). Wiki và graph đều không hoà vốn: mỗi câu còn đắt hơn flat và accuracy thấp hơn (80–84%), vì tóm tắt/văn bản hoá làm mất chi tiết mà câu hỏi cụ thể cần. Giá trị riêng của wiki là phát hiện mâu thuẫn giữa các trang (q11, 22 dòng `CONFLICT:`), rất hữu ích cho đội viết tài liệu, nên chạy nó định kỳ để sửa tài liệu thay vì để trả lời người dùng. Graph chỉ nên cân nhắc khi corpus lớn hơn nhiều, có nhiều câu hỏi đa bước thật sự, và sau khi sửa `textualize` để giữ đủ đoạn văn gốc.
