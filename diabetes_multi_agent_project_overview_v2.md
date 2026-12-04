# Diabetes Multi-Agent System

## Tài liệu tổng quan, kiến trúc, cấu trúc thư mục và quy trình xây dựng Knowledge Graph

> **Tên đề tài đề xuất:** Xây dựng hệ thống đa tác tử hỗ trợ ước tính
> nguy cơ và cung cấp thông tin về bệnh tiểu đường dựa trên Deep
> Learning, RAG và Knowledge Graph.\
> **Tên thư mục:** `diabetes_multi_agent`\
> **Ngôn ngữ chính:** Python\
> **Giao diện:** Streamlit\
> **Graph database:** Neo4j\
> **Container:** Docker Compose (giai đoạn đầu dùng để chạy Neo4j)

------------------------------------------------------------------------

# 1. Tổng quan dự án

## 1.1. Mục tiêu

Xây dựng hệ thống Multi-Agent có khả năng:

1.  Tiếp nhận câu hỏi về bệnh tiểu đường và truy xuất kiến thức từ các
    nguồn được cung cấp.
2.  Tiếp nhận các chỉ số sức khỏe phù hợp với dataset và mô hình đã huấn
    luyện để ước tính nguy cơ.
3.  Kết hợp kết quả mô hình với thông tin tham khảo có nguồn.
4.  Hiển thị kết quả, nguồn tham khảo và giới hạn của hệ thống.

Hai luồng nghiệp vụ chính:

-   **Hỏi đáp kiến thức:** Người dùng hỏi → Coordinator → RAG Agent →
    truy xuất tài liệu/Knowledge Graph → câu trả lời kèm nguồn.
-   **Ước tính nguy cơ:** Người dùng nhập dữ liệu → Coordinator →
    Prediction Agent → mô hình Deep Learning → kết quả dự đoán; khi cần,
    RAG Agent truy xuất thông tin giải thích liên quan.

## 1.2. Phạm vi và giới hạn

Đây là công cụ hỗ trợ tra cứu thông tin và ước tính nguy cơ, không phải
hệ thống chẩn đoán lâm sàng. Kết quả không thay thế bác sĩ, xét nghiệm
hoặc quy trình khám chữa bệnh.

Cần phân biệt:

-   **Deep Learning:** dự đoán dựa trên dataset, đặc trưng và quy trình
    huấn luyện đã xác định.
-   **Knowledge Graph:** biểu diễn các thực thể và mối quan hệ được
    trích xuất/chuẩn hóa từ nguồn tri thức.
-   **RAG:** truy xuất đoạn tài liệu và/hoặc thông tin graph làm ngữ
    cảnh trả lời.
-   **LLM/Agent:** điều phối, diễn giải và trình bày; không được tự tạo
    bằng chứng y khoa.

------------------------------------------------------------------------

# 2. Dữ liệu đầu vào

## 2.1. Nguồn tri thức cho RAG và Knowledge Graph

Yêu cầu đầu vào tối thiểu theo kế hoạch:

-   03 URL website có nội dung liên quan đến bệnh tiểu đường.
-   01 file PDF có nội dung liên quan đến bệnh tiểu đường.

Ưu tiên nguồn từ cơ quan y tế, bệnh viện, tổ chức chuyên môn hoặc tài
liệu có tác giả và ngày cập nhật rõ ràng.

Danh sách nguồn lưu tại `config/sources.json`:

``` json
{
  "web_sources": [
    "https://example.org/diabetes-page-1",
    "https://example.org/diabetes-page-2",
    "https://example.org/diabetes-page-3"
  ],
  "pdf_sources": [
    "data/raw/pdf/diabetes_guide.pdf"
  ]
}
```

Các URL trên chỉ là ví dụ, cần thay bằng ba URL thực tế. Đặt PDF đúng
đường dẫn khai báo.

Mỗi nguồn nên lưu metadata:

-   `source_id`: định danh duy nhất.
-   `source_type`: website hoặc PDF.
-   `url` hoặc `file_name`.
-   `title`.
-   `author` hoặc tổ chức phát hành nếu có.
-   `published_date` hoặc `updated_date` nếu có.
-   `collected_at`.
-   `status`: trạng thái thu thập.

Giữ metadata xuyên suốt quá trình làm sạch, chunking, trích xuất entity
và tạo graph để có thể truy ngược tri thức về nguồn gốc.

## 2.2. Dataset huấn luyện Deep Learning

Dữ liệu website/PDF không thay thế dataset dạng bảng dùng để huấn luyện
mô hình.

Đặt dataset tại `data/training/diabetes.csv`. Ví dụ một bộ dữ liệu có
thể chứa:

  Cột         Ý nghĩa minh họa
  ----------- --------------------
  `Glucose`   Chỉ số glucose
  `BMI`       Chỉ số khối cơ thể
  `Age`       Tuổi
  `Outcome`   Nhãn mục tiêu

Đây chỉ là ví dụ. Phải kiểm tra dataset thực tế để xác định cột, đơn vị,
giá trị thiếu, nhãn và đặc trưng. Không giả định mọi dataset tiểu đường
có cùng cấu trúc.

------------------------------------------------------------------------

# 3. Kiến trúc tổng thể

## 3.1. Thành phần

  -----------------------------------------------------------------------
  Thành phần              Vai trò                 Công nghệ dự kiến
  ----------------------- ----------------------- -----------------------
  Data Ingestion          Thu thập website và PDF Python, Requests,
                                                  BeautifulSoup, pypdf

  Text Processing         Làm sạch, chuẩn hóa,    Python, text splitter
                          chia chunk              

  Entity/Relation         Trích xuất thực thể và  Python, quy tắc/LLM có
  Extraction              quan hệ                 kiểm tra

  Knowledge Graph         Lưu node, relationship, Neo4j, Cypher
                          properties              

  RAG Agent               Truy xuất và trả lời có Python, LangChain tùy
                          căn cứ                  chọn, LLM

  Prediction Agent        Tiền xử lý và gọi model Python,
                                                  TensorFlow/Keras hoặc
                                                  framework được chọn

  Coordinator Agent       Phân loại yêu cầu, điều Python
                          phối agent              

  UI                      Nhận yêu cầu và hiển    Streamlit
                          thị kết quả             

  Container               Chạy Neo4j              Docker Compose
  -----------------------------------------------------------------------

## 3.2. Sơ đồ kiến trúc

``` mermaid
flowchart TD
    U[Người dùng] --> UI[Streamlit UI]
    UI --> CO[Coordinator Agent]
    CO -->|Câu hỏi kiến thức| RAG[RAG Agent]
    CO -->|Dữ liệu sức khỏe| PA[Prediction Agent]

    RAG --> RET[Retrieval: chunks và graph]
    RET --> KG[(Neo4j Knowledge Graph)]
    RET --> DOC[Document/Chunk Store]

    PA --> PRE[Validate và Preprocess]
    PRE --> DL[Deep Learning Model]
    DL --> OUT[Kết quả ước tính]

    RAG --> CO
    OUT --> CO
    CO --> RESP[Tổng hợp câu trả lời, nguồn và giới hạn]
    RESP --> UI
```

## 3.3. Luồng hỏi đáp kiến thức

1.  Người dùng nhập câu hỏi.
2.  Coordinator nhận diện yêu cầu hỏi đáp.
3.  RAG Agent truy xuất các chunk liên quan và/hoặc truy vấn Neo4j.
4.  Lấy nội dung cùng metadata nguồn.
5.  LLM tạo câu trả lời dựa trên ngữ cảnh.
6.  UI hiển thị câu trả lời và nguồn.

## 3.4. Luồng ước tính nguy cơ

1.  Người dùng nhập các trường mà mô hình hỗ trợ.
2.  UI và Prediction Agent kiểm tra dữ liệu.
3.  Coordinator gọi Prediction Agent.
4.  Agent sử dụng đúng preprocessor đã lưu cùng model.
5.  Model trả đầu ra theo schema đã định nghĩa.
6.  Khi cần, Coordinator gọi RAG Agent để truy xuất thông tin tham khảo.
7.  UI trình bày kết quả, giới hạn và khuyến nghị tìm tư vấn y tế phù
    hợp.

------------------------------------------------------------------------

# 4. Pipeline xây dựng Knowledge Graph và RAG

## 4.1. Pipeline dữ liệu

``` mermaid
flowchart TD
    A[03 Website URLs] --> B[Web Loader]
    C[01 PDF] --> D[PDF Loader]
    B --> E[Text Cleaning]
    D --> E
    E --> F[Document Normalization]
    F --> G[Chunking + Metadata]
    G --> H[Documents / Chunks]
    H --> I[Entity & Relation Extraction]
    I --> J[Graph Builder]
    J --> K[(Neo4j)]
    H --> L[RAG Retrieval Index]
    J --> M[Cypher scripts]
    M --> N[.cypher files]
```

## 4.2. Các bước

1.  **Web Loader:** tải nội dung từ ba URL và trích xuất phần nội dung
    chính.
2.  **PDF Loader:** trích xuất văn bản từ PDF, giữ số trang nếu có.
3.  **Text Cleaner:** chuẩn hóa văn bản, loại bỏ thành phần không cần
    thiết.
4.  **Document Normalization:** đưa dữ liệu về định dạng thống nhất.
5.  **Chunking:** chia tài liệu thành đoạn; mỗi chunk giữ `source_id`,
    URL/tên file, tiêu đề và số trang.
6.  **Entity Extraction:** xác định các thực thể như bệnh, triệu chứng,
    yếu tố nguy cơ, xét nghiệm, phương pháp điều trị.
7.  **Relation Extraction:** xác định quan hệ giữa các thực thể, kèm
    nguồn hỗ trợ.
8.  **Graph Builder:** chuyển dữ liệu đã kiểm tra thành câu lệnh Cypher
    và ghi vào Neo4j.
9.  **RAG Retrieval:** lập chỉ mục hoặc chuẩn bị cơ chế tìm kiếm chunks
    để truy xuất khi hỏi đáp.

Không nên đưa trực tiếp kết quả trích xuất chưa kiểm tra vào graph. Cần
có bước chuẩn hóa tên thực thể, loại bỏ trùng lặp và xác minh quan hệ
theo nguồn.

## 4.3. Phân biệt dữ liệu RAG và Knowledge Graph

-   **Chunks:** lưu đoạn văn bản gốc/đã làm sạch cùng metadata, phục vụ
    truy xuất ngữ cảnh.
-   **Knowledge Graph:** lưu các thực thể và quan hệ có cấu trúc.
-   **Neo4j:** database đang lưu graph.
-   **Cypher:** ngôn ngữ truy vấn và thao tác graph.
-   **File `.cypher`:** file văn bản chứa các câu lệnh Cypher; không
    phải bản thân database.

Không bắt buộc toàn bộ nội dung tài liệu phải được chuyển thành node. Có
thể giữ chunks trong kho tài liệu/vector store và chỉ đưa các thực
thể/quan hệ cần thiết vào Neo4j.

------------------------------------------------------------------------

# 5. Thiết kế Knowledge Graph trên Neo4j

## 5.1. Node labels gợi ý

-   `Disease`
-   `Symptom`
-   `RiskFactor`
-   `Test`
-   `Treatment`
-   `MedicalSource`
-   `Document`
-   `Chunk`

## 5.2. Relationship types gợi ý

-   `HAS_SYMPTOM`
-   `HAS_RISK_FACTOR`
-   `ASSESSED_BY`
-   `TREATED_BY`
-   `HAS_CHUNK`
-   `EXTRACTED_FROM`
-   `SUPPORTED_BY`

Đây là schema khởi đầu, không phải khẳng định y khoa. Cần xác định rõ
chiều quan hệ, thuộc tính và nguồn chứng cứ cho từng quan hệ.

## 5.3. Thuộc tính đề xuất

Node `MedicalSource`/`Document` có thể lưu:

-   `source_id`
-   `source_type`
-   `title`
-   `url`
-   `file_name`
-   `author`
-   `published_date`
-   `collected_at`

Node `Chunk` có thể lưu:

-   `chunk_id`
-   `text`
-   `source_id`
-   `source_type`
-   `source_url`
-   `file_name`
-   `page_number`
-   `title`

Các quan hệ tri thức quan trọng nên có thuộc tính hoặc liên kết nguồn để
biết thông tin được lấy từ đâu. Có thể tạo một node `MedicalSource` rồi
nối các thực thể/đoạn trích tới nguồn đó.

------------------------------------------------------------------------

# 6. File `.cypher`: tạo, lưu trữ, chạy và xuất

## 6.1. File `.cypher` là gì?

`.cypher` là phần mở rộng thường dùng cho file văn bản chứa câu lệnh
Cypher. File có thể chứa:

-   Tạo constraint và index.
-   Tạo node.
-   Tạo relationship.
-   Cập nhật thuộc tính.
-   Truy vấn kiểm tra dữ liệu.
-   Các lệnh xóa hoặc nạp lại dữ liệu (cần kiểm soát cẩn thận).

**Neo4j không tự động tạo một file `.cypher` hoàn chỉnh sau khi bạn nạp
dữ liệu.** Project cần chủ động sinh/lưu các câu lệnh Cypher hoặc dùng
công cụ export phù hợp.

## 6.2. Quan hệ giữa Neo4j và `.cypher`

  -----------------------------------------------------------------------
  Thành phần                          Ý nghĩa
  ----------------------------------- -----------------------------------
  Neo4j Database                      Nơi lưu Knowledge Graph thực tế

  Node                                Thực thể trong graph

  Relationship                        Mối quan hệ giữa các node

  Properties                          Thuộc tính của node/relationship

  Cypher                              Ngôn ngữ truy vấn và thao tác graph

  File `.cypher`                      File chứa các câu lệnh Cypher để
                                      chạy/tái tạo hoặc thao tác graph
  -----------------------------------------------------------------------

Khi chạy các câu lệnh trong file, Neo4j thực thi chúng và tạo/cập nhật
dữ liệu trong database. RAG Agent khi hệ thống hoạt động sẽ kết nối trực
tiếp tới Neo4j; thông thường Agent không đọc file `.cypher` mỗi lần trả
lời.

## 6.3. Cấu trúc file Cypher đề xuất

``` text
knowledge_graph/
├── __init__.py
├── neo4j_connection.py
├── entity_extractor.py
├── graph_builder.py
├── graph_queries.py
├── export_graph.py
└── cypher/
    ├── 01_schema.cypher
    ├── 02_constraints_indexes.cypher
    ├── 03_create_nodes.cypher
    ├── 04_create_relationships.cypher
    ├── 05_validation_queries.cypher
    └── diabetes_knowledge_graph.cypher
```

Vai trò:

  -----------------------------------------------------------------------
  File                                Nội dung
  ----------------------------------- -----------------------------------
  `01_schema.cypher`                  Các quy ước schema, mẫu cấu trúc
                                      graph

  `02_constraints_indexes.cypher`     Constraint và index

  `03_create_nodes.cypher`            Các câu lệnh tạo node

  `04_create_relationships.cypher`    Các câu lệnh tạo quan hệ

  `05_validation_queries.cypher`      Truy vấn kiểm tra node,
                                      relationship, nguồn

  `diabetes_knowledge_graph.cypher`   File tổng hợp có thể chạy lại để
                                      dựng graph (nếu được sinh đầy đủ và
                                      đúng thứ tự)
  -----------------------------------------------------------------------

Các file có thể được chia nhỏ để dễ quản lý; file tổng hợp là tùy chọn.
Tránh duy trì nhiều bản sao không đồng bộ.

## 6.4. Ví dụ Cypher minh họa

Ví dụ dưới đây chỉ minh họa cú pháp và cấu trúc, không phải tri thức y
khoa đã được xác minh:

``` cypher
MERGE (d:Disease {name: "Diabetes"})
SET d.description = "Thông tin bệnh được mô tả trong nguồn tham khảo";

MERGE (s:Symptom {name: "Example symptom"});

MERGE (d)-[:HAS_SYMPTOM]->(s);
```

Nên ưu tiên `MERGE` thay vì `CREATE` khi cần chạy lại pipeline mà không
muốn tạo node/relationship trùng lặp. Tuy nhiên, `MERGE` cần có khóa
định danh ổn định và constraint phù hợp.

Ví dụ tạo constraint:

``` cypher
CREATE CONSTRAINT disease_name_unique IF NOT EXISTS
FOR (d:Disease)
REQUIRE d.name IS UNIQUE;
```

Truy vấn kiểm tra:

``` cypher
MATCH (n)
RETURN labels(n) AS labels, n
LIMIT 100;
```

Kiểm tra quan hệ:

``` cypher
MATCH (a)-[r]->(b)
RETURN a, r, b
LIMIT 100;
```

## 6.5. Ai tạo file `.cypher`?

Trong thiết kế project này, `graph_builder.py` có thể chịu trách nhiệm:

1.  Nhận danh sách entity và relationship đã chuẩn hóa.
2.  Kiểm tra trường bắt buộc và định danh.
3.  Tạo câu lệnh Cypher an toàn, hoặc gọi Neo4j driver theo tham số.
4.  Ghi script vào thư mục `knowledge_graph/cypher/` nếu cần lưu script.
5.  Thực thi câu lệnh lên Neo4j.
6.  Ghi log số node/relationship tạo mới hoặc cập nhật.

Có hai cách triển khai:

-   **Cách A -- Sinh script:** Python sinh file `.cypher`, sau đó người
    phát triển chạy script trong Neo4j Browser hoặc công cụ phù hợp.
-   **Cách B -- Ghi trực tiếp:** Python dùng Neo4j Driver gửi Cypher
    parameterized trực tiếp tới database. Có thể đồng thời lưu lại
    script/log phục vụ kiểm tra.

Không nên ghép dữ liệu người dùng trực tiếp vào chuỗi Cypher bằng nối
chuỗi. Dùng query parameters để tránh lỗi cú pháp và rủi ro injection.

## 6.6. Chạy file `.cypher`

Có thể mở Neo4j Browser tại `http://localhost:7474`, đăng nhập vào
database và chạy nội dung script. Với file lớn, nên dùng công cụ/import
workflow phù hợp thay vì dán toàn bộ vào trình duyệt.

Có thể dùng Neo4j command-line/import/backup tools tùy phiên bản và quy
mô dữ liệu. Cần kiểm tra cú pháp và công cụ tương thích với phiên bản
Neo4j đang dùng.

## 6.7. Export và backup không giống nhau

-   **Export `.cypher`:** lưu các câu lệnh tái tạo một phần hoặc toàn bộ
    graph; mức độ đầy đủ phụ thuộc cách export.
-   **Backup Neo4j:** sao lưu database theo công cụ backup được hỗ trợ,
    có thể bảo toàn nhiều thành phần database mà script Cypher không thể
    hiện đầy đủ.

Vì vậy, không xem một file `.cypher` bất kỳ là bản backup hoàn chỉnh.
Với dữ liệu quan trọng, cần có quy trình backup/restore riêng.

------------------------------------------------------------------------

# 7. Các Agent

## 7.1. RAG Agent

**File:** `agents/rag_agent.py`

Nhiệm vụ:

-   Nhận câu hỏi.
-   Truy xuất chunks và/hoặc graph facts.
-   Giữ metadata nguồn.
-   Tạo context.
-   Gọi LLM để trả lời dựa trên context.
-   Trả nội dung, nguồn và trạng thái đủ/thiếu bằng chứng.

Ví dụ schema đầu ra:

``` json
{
  "answer": "Câu trả lời dựa trên nội dung được truy xuất.",
  "sources": [
    {
      "source_id": "source_01",
      "source_type": "website",
      "url": "https://example.org/diabetes-page-1"
    }
  ],
  "retrieved_chunks": ["chunk_001"],
  "insufficient_evidence": false
}
```

Nếu không có bằng chứng phù hợp, Agent cần nêu rõ giới hạn thay vì tự
suy đoán.

## 7.2. Prediction Agent

**File:** `agents/prediction_agent.py`

Nhiệm vụ:

-   Nhận dữ liệu sức khỏe.
-   Kiểm tra trường, kiểu và phạm vi.
-   Gọi `deep_learning/predict.py`.
-   Trả kết quả và phiên bản model.
-   Nêu giới hạn của kết quả.

Ví dụ schema:

``` json
{
  "prediction": 0,
  "probability": null,
  "model_version": "v1",
  "status": "success",
  "limitations": [
    "Kết quả chỉ mang tính hỗ trợ ước tính nguy cơ."
  ]
}
```

Chỉ điền `probability` nếu model thực sự cung cấp xác suất và cách diễn
giải đã được đánh giá. Không tự đặt ngưỡng khi chưa có cơ sở.

## 7.3. Coordinator Agent

**File:** `agents/coordinator_agent.py`

Nhiệm vụ:

-   Nhận yêu cầu từ UI.
-   Phân loại yêu cầu.
-   Gọi RAG Agent, Prediction Agent hoặc cả hai.
-   Xử lý lỗi.
-   Tổng hợp kết quả và nguồn.
-   Trả response thống nhất cho UI.

## 7.4. Prompt

**File:** `agents/prompts.py`

Quản lý prompt phân loại yêu cầu, RAG, tổng hợp và xử lý thiếu bằng
chứng. Prompt cần yêu cầu tách biệt dữ liệu nguồn, kết quả model và phần
diễn giải.

------------------------------------------------------------------------

# 8. Deep Learning

## 8.1. Pipeline

``` mermaid
flowchart TD
    A[diabetes.csv] --> B[Load và validate]
    B --> C[Preprocessing]
    C --> D[Train / Validation / Test]
    D --> E[Model Training]
    E --> F[Evaluation]
    F --> G[Save model + preprocessor]
    G --> H[Prediction function]
    H --> I[Prediction Agent]
```

## 8.2. Các file

-   `deep_learning/preprocess.py`: đọc và tiền xử lý dataset.
-   `deep_learning/train.py`: huấn luyện.
-   `deep_learning/evaluate.py`: đánh giá.
-   `deep_learning/predict.py`: nạp model và dự đoán.

## 8.3. Đánh giá

Các chỉ số có thể gồm Accuracy, Precision, Recall, F1-score, ROC-AUC và
confusion matrix. Cần phân tích false negative/false positive, mất cân
bằng lớp và lựa chọn ngưỡng. Không chọn model chỉ dựa vào accuracy.

## 8.4. Lưu model

`models/` có thể chứa model, preprocessor, metadata phiên bản, danh sách
và thứ tự feature, cùng cấu hình cần thiết cho inference. Phải đảm bảo
tiền xử lý khi dự đoán giống với lúc huấn luyện.

------------------------------------------------------------------------

# 9. Giao diện Streamlit

`app.py` là điểm chạy ứng dụng. Gợi ý hai khu vực:

### Khu vực 1 -- Chatbot kiến thức

-   Ô nhập câu hỏi.
-   Câu trả lời.
-   Nguồn tham khảo.
-   Lịch sử hội thoại nếu cần.

### Khu vực 2 -- Ước tính nguy cơ

-   Chỉ hiển thị feature mà model hỗ trợ.
-   Đơn vị đo rõ ràng.
-   Kiểm tra dữ liệu.
-   Hiển thị kết quả và giới hạn.

------------------------------------------------------------------------

# 10. Cấu trúc thư mục đầy đủ

``` text
diabetes_multi_agent/
│
├── app.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
├── docker-compose.yml
│
├── config/
│   ├── __init__.py
│   ├── config.py
│   └── sources.json
│
├── data/
│   ├── raw/
│   │   ├── urls/
│   │   │   ├── source_01.txt
│   │   │   ├── source_02.txt
│   │   │   └── source_03.txt
│   │   └── pdf/
│   │       └── diabetes_guide.pdf
│   ├── processed/
│   │   ├── documents.json
│   │   ├── chunks.json
│   │   └── graph_data.json
│   └── training/
│       └── diabetes.csv
│
├── ingestion/
│   ├── __init__.py
│   ├── web_loader.py
│   ├── pdf_loader.py
│   ├── text_cleaner.py
│   ├── chunking.py
│   └── pipeline.py
│
├── knowledge_graph/
│   ├── __init__.py
│   ├── neo4j_connection.py
│   ├── entity_extractor.py
│   ├── graph_builder.py
│   ├── graph_queries.py
│   ├── export_graph.py
│   └── cypher/
│       ├── 01_schema.cypher
│       ├── 02_constraints_indexes.cypher
│       ├── 03_create_nodes.cypher
│       ├── 04_create_relationships.cypher
│       ├── 05_validation_queries.cypher
│       └── diabetes_knowledge_graph.cypher
│
├── agents/
│   ├── __init__.py
│   ├── rag_agent.py
│   ├── prediction_agent.py
│   ├── coordinator_agent.py
│   └── prompts.py
│
├── deep_learning/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   ├── diabetes_model.keras
│   ├── preprocessor.pkl
│   └── model_metadata.json
│
├── ui/
│   ├── __init__.py
│   ├── chat_interface.py
│   └── prediction_interface.py
│
├── utils/
│   ├── __init__.py
│   ├── logger.py
│   └── helpers.py
│
└── tests/
    ├── test_ingestion.py
    ├── test_knowledge_graph.py
    ├── test_rag_agent.py
    ├── test_prediction.py
    └── test_coordinator.py
```

## 10.1. Trách nhiệm từng thư mục

  -----------------------------------------------------------------------
  Thư mục/file                        Trách nhiệm
  ----------------------------------- -----------------------------------
  `config/`                           Cấu hình, danh sách nguồn

  `data/raw/`                         PDF và nội dung nguồn thô

  `data/processed/`                   Documents, chunks, graph data đã xử
                                      lý

  `data/training/`                    Dataset huấn luyện

  `ingestion/`                        Thu thập và xử lý dữ liệu nguồn

  `knowledge_graph/`                  Kết nối Neo4j, trích xuất, xây dựng
                                      và truy vấn graph

  `knowledge_graph/cypher/`           Script Cypher để tạo schema, node,
                                      relationship, kiểm tra và tái tạo
                                      graph

  `agents/`                           Các Agent và điều phối

  `deep_learning/`                    Huấn luyện, đánh giá, inference

  `models/`                           Model và preprocessor đã lưu

  `ui/`                               Thành phần giao diện

  `utils/`                            Logging và hàm dùng chung

  `tests/`                            Kiểm thử
  -----------------------------------------------------------------------

Các file model, dữ liệu và script `.cypher` là sản phẩm được sinh ra
hoặc bổ sung trong quá trình triển khai; không nhất thiết phải tồn tại
ngay khi khởi tạo repository.

------------------------------------------------------------------------

# 11. Docker và môi trường chạy

## 11.1. Phương án ban đầu

-   Python chạy trực tiếp trong virtual environment.
-   Neo4j chạy trong Docker.
-   Streamlit chạy local.
-   Python kết nối Neo4j bằng Bolt tại `bolt://localhost:7687`.

## 11.2. `docker-compose.yml`

``` yaml
services:
  neo4j:
    image: neo4j:5
    container_name: diabetes_neo4j
    ports:
      - "7474:7474"
      - "7687:7687"
    environment:
      NEO4J_AUTH: ${NEO4J_USERNAME}/${NEO4J_PASSWORD}
    volumes:
      - neo4j_data:/data
      - neo4j_logs:/logs
    restart: unless-stopped

volumes:
  neo4j_data:
  neo4j_logs:
```

`.env` local:

``` env
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=thay_bang_mat_khau_rieng
```

Không commit `.env` lên Git.

## 11.3. Lệnh thường dùng

``` bash
docker compose up -d
docker ps
docker compose logs -f neo4j
docker compose down
```

`docker compose down -v` xóa volume được khai báo và có thể làm mất dữ
liệu Neo4j; chỉ dùng khi chủ đích xóa dữ liệu hoặc đã backup.

Neo4j Browser: `http://localhost:7474`\
Bolt: `bolt://localhost:7687`

------------------------------------------------------------------------

# 12. Thư viện dự kiến

Ví dụ `requirements.txt` ban đầu:

``` text
streamlit
neo4j
langchain
langchain-community
langchain-text-splitters
langchain-openai
pypdf
beautifulsoup4
requests
tensorflow
scikit-learn
pandas
numpy
python-dotenv
```

Cần khóa phiên bản tương thích sau khi kiểm thử. Chọn Python phù hợp với
TensorFlow và các thư viện thực tế. Chỉ cài các gói thực sự sử dụng.

Tạo môi trường:

``` bash
python -m venv .venv
```

Kích hoạt trên Windows PowerShell:

``` powershell
.\.venv\Scripts\Activate.ps1
```

Cài đặt:

``` bash
pip install -r requirements.txt
```

Chạy ứng dụng:

``` bash
streamlit run app.py
```

------------------------------------------------------------------------

# 13. Lộ trình triển khai

## Giai đoạn 1 -- Môi trường

-   Tạo cấu trúc project.
-   Tạo virtual environment.
-   Cài dependencies cơ bản.
-   Cài Docker Desktop.
-   Khởi chạy Neo4j.
-   Kiểm tra kết nối Python--Neo4j.

**Đầu ra:** môi trường chạy được và kết nối Neo4j thành công.

## Giai đoạn 2 -- Ingestion

-   Chốt ba URL và một PDF.
-   Viết web/PDF loader.
-   Làm sạch và chuẩn hóa.
-   Chunking và metadata.
-   Lưu documents/chunks.

**Đầu ra:** dữ liệu đã xử lý, truy ngược được nguồn.

## Giai đoạn 3 -- Knowledge Graph và Cypher

-   Chốt node labels, relationship types, properties.
-   Trích xuất entity và relation.
-   Chuẩn hóa và kiểm tra dữ liệu.
-   Sinh script Cypher hoặc ghi trực tiếp bằng Neo4j Driver.
-   Tạo schema/constraint/index.
-   Nạp node và relationship.
-   Kiểm tra graph trong Neo4j Browser.
-   Lưu các file `.cypher` cần thiết.
-   Thử chạy lại script trên database thử nghiệm để kiểm tra khả năng
    tái tạo.
-   Thiết lập backup riêng nếu dữ liệu cần bảo toàn.

**Đầu ra:** Neo4j có Knowledge Graph; thư mục `knowledge_graph/cypher/`
có các script phục vụ xây dựng, kiểm tra hoặc tái tạo graph.

## Giai đoạn 4 -- RAG

-   Chọn graph, vector hoặc hybrid retrieval.
-   Xây dựng retrieval pipeline.
-   Kết nối LLM nếu cần.
-   Trả lời có nguồn.
-   Kiểm thử câu hỏi thiếu bằng chứng.

**Đầu ra:** RAG Agent trả lời dựa trên nguồn đã nạp.

## Giai đoạn 5 -- Deep Learning

-   Chốt dataset và feature.
-   Tiền xử lý.
-   Chia train/validation/test.
-   Huấn luyện và đánh giá.
-   Lưu model và preprocessor.
-   Viết hàm inference.

**Đầu ra:** Prediction Agent có thể gọi model đã lưu.

## Giai đoạn 6 -- Coordinator

-   Phân loại yêu cầu.
-   Điều phối RAG/Prediction.
-   Kết hợp kết quả khi cần.
-   Xử lý lỗi và chuẩn hóa response.

**Đầu ra:** Multi-Agent hoạt động theo các luồng đã thiết kế.

## Giai đoạn 7 -- UI, kiểm thử và demo

-   Xây dựng Streamlit.
-   Tích hợp hai luồng.
-   Hiển thị nguồn và giới hạn.
-   Kiểm thử từng module và end-to-end.
-   Chuẩn bị kịch bản demo.

**Đầu ra:** hệ thống demo được từ giao diện.

------------------------------------------------------------------------

# 14. Kiểm thử và tiêu chí đánh giá

## 14.1. Ingestion

-   Thu thập/đọc đủ nguồn.
-   Lưu metadata.
-   Ghi nhận nguồn lỗi.
-   Không làm mất thông tin nguồn khi chunking.

## 14.2. Knowledge Graph

-   Node/relationship đúng schema.
-   Có định danh ổn định và hạn chế trùng lặp.
-   Truy vấn được bằng Cypher.
-   Truy ngược được nguồn hỗ trợ.
-   Script Cypher có thể chạy lại an toàn trong môi trường thử nghiệm
    nếu được thiết kế để idempotent.

## 14.3. RAG

-   Câu trả lời liên quan câu hỏi.
-   Nội dung được hỗ trợ bởi context.
-   Nguồn hiển thị chính xác.
-   Nêu rõ khi thiếu bằng chứng.

## 14.4. Deep Learning

-   Tiền xử lý train/inference nhất quán.
-   Test set độc lập.
-   Metrics phù hợp.
-   Phân tích false negative/false positive.
-   Có thông tin model version.

## 14.5. Multi-Agent

-   Điều phối đúng Agent.
-   Có xử lý lỗi.
-   Phân biệt dự đoán và tư vấn kiến thức.
-   Không đưa ra kết luận vượt quá bằng chứng.

------------------------------------------------------------------------

# 15. Bảo mật và quản lý dữ liệu

-   Không commit API key, password hoặc `.env`.
-   Không đưa thông tin nhận dạng bệnh nhân vào dữ liệu demo công khai.
-   Kiểm tra bản quyền và điều khoản nguồn.
-   Không log dữ liệu sức khỏe nhạy cảm nếu không cần thiết.
-   Sao lưu Neo4j trước thao tác xóa/nạp lại dữ liệu.
-   Kiểm soát nội dung Cypher được thực thi; dùng query parameters.
-   Tách dữ liệu thô, dữ liệu đã xử lý và dữ liệu huấn luyện.

`.gitignore` gợi ý:

``` gitignore
.venv/
__pycache__/
*.py[cod]
.env
.streamlit/secrets.toml
data/raw/
data/processed/
data/training/
models/
*.log
.DS_Store
.vscode/
```

Nếu cần chia sẻ script `.cypher` trong repository, có thể commit các
script schema/seed đã được rà soát; không commit thông tin bí mật hoặc
dữ liệu cá nhân. Cần cân nhắc dung lượng và quyền sử dụng trước khi
commit dữ liệu/model.

------------------------------------------------------------------------

# 16. Kịch bản demo

## Demo 1 -- Thu thập dữ liệu

1.  Mở `sources.json`.
2.  Chạy ingestion pipeline.
3.  Hiển thị trạng thái ba website và PDF.
4.  Hiển thị số documents/chunks.
5.  Kiểm tra metadata nguồn.

## Demo 2 -- Knowledge Graph

1.  Chạy graph builder.
2.  Cho thấy các script `.cypher` đã sinh/lưu.
3.  Thực thi script hoặc chạy pipeline nạp graph.
4.  Mở Neo4j Browser.
5.  Trình bày nodes, relationships và truy vấn Cypher.
6.  Truy ngược một thực thể/quan hệ về nguồn.

## Demo 3 -- RAG

1.  Mở Streamlit.
2.  Đặt câu hỏi.
3.  Hiển thị chunks/graph facts được truy xuất.
4.  Hiển thị câu trả lời và nguồn.

## Demo 4 -- Deep Learning

1.  Nhập dữ liệu hợp lệ.
2.  Gọi Prediction Agent.
3.  Hiển thị kết quả model.
4.  Nêu giới hạn của mô hình.

## Demo 5 -- Multi-Agent

1.  Gửi yêu cầu cần cả dự đoán và thông tin tham khảo.
2.  Coordinator gọi các Agent tương ứng.
3.  Hiển thị kết quả tổng hợp, nguồn và giới hạn.

------------------------------------------------------------------------

# 17. Các quyết định cần chốt

Các nội dung sau vẫn cần xác định trước hoặc trong quá trình triển khai:

1.  Ba URL website cụ thể.
2.  File PDF cụ thể.
3.  Dataset Deep Learning, giấy phép, feature và label.
4.  Kiến trúc và cách đánh giá model.
5.  LLM/API hoặc mô hình local.
6.  Cơ chế retrieval: graph, vector hay hybrid.
7.  Framework orchestration hay tự triển khai Coordinator.
8.  Schema Knowledge Graph chính thức.
9.  Quy trình sinh, chạy, versioning và backup file `.cypher`.
10. Phạm vi Docker: chỉ Neo4j hay đóng gói thêm ứng dụng ở giai đoạn
    triển khai.

Các lựa chọn trong tài liệu là đề xuất thiết kế, không có nghĩa là đã
được triển khai hoặc chốt.

------------------------------------------------------------------------

# 18. Kết luận

Hệ thống gồm các khối:

-   **Ingestion:** thu thập tối thiểu 3 URL và 1 PDF.
-   **Processing:** làm sạch, chuẩn hóa, chia chunks và giữ metadata.
-   **Knowledge Graph:** trích xuất entity/relationship và lưu trong
    Neo4j.
-   **Cypher scripts:** lưu các câu lệnh tạo schema, node, relationship,
    kiểm tra và tái tạo graph khi cần.
-   **RAG Agent:** truy xuất tri thức và trả lời kèm nguồn.
-   **Deep Learning Agent:** ước tính nguy cơ từ dataset huấn luyện
    riêng.
-   **Coordinator Agent:** điều phối và tổng hợp.
-   **Streamlit:** giao diện người dùng.
-   **Docker:** chạy Neo4j ở giai đoạn đầu, có thể mở rộng sau.

**Thứ tự ưu tiên:** Môi trường → Ingestion → Knowledge Graph/Cypher →
RAG → Deep Learning → Coordinator → UI → kiểm thử và demo.

Tài liệu này là bản thiết kế ban đầu. Cần cập nhật khi nguồn dữ liệu,
dataset, model, LLM, schema graph và quy trình triển khai thực tế được
chốt.
