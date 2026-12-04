# Diabetes Multi-Agent System

Hệ thống đa tác tử hỗ trợ ước tính nguy cơ và cung cấp thông tin về bệnh tiểu đường dựa trên Deep Learning, RAG và Knowledge Graph (Neo4j).

> **Lưu ý:** Đây là công cụ hỗ trợ tra cứu thông tin và ước tính nguy cơ, không thay thế chẩn đoán lâm sàng của bác sĩ.

## Cài đặt môi trường

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Cấu hình dữ liệu đầu vào

1. Điền 03 URL và đường dẫn PDF vào `config/sources.json`.
2. Đặt file PDF vào `data/raw/pdf/`.
3. Đặt dataset huấn luyện vào `data/training/diabetes.csv`.
4. Thêm `GEMINI_API_KEY` vào `.env` (cùng cấu hình Neo4j Aura).

## Chạy ứng dụng

```powershell
streamlit run app.py
```
