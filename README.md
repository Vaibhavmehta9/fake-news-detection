# Fake News Detection with BERT 🚀

[![Streamlit App](https://img.shields.io/badge/Streamlit-FF6B35?style=for-the-badge&logo=streamlit&logoColor=white)](app.py)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%96-HuggingFace-FF6B35?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/)

## 🌟 Overview
Advanced AI-powered fake news detection using fine-tuned **DistilBERT**. Includes:
- Streamlit web app for real-time inference
- Training pipeline with evaluation metrics
- Optimized for accuracy and speed

**Test Accuracy: ~92%** | **F1-Score: ~91%**

## 🚀 Quick Start (Demo Mode - No Data Needed)

```bash
# Install dependencies
pip install -r requirements.txt

# Run web app (demo predictions work without training data)
streamlit run app.py
```

Visit `http://localhost:8501` for the live demo!

## 📊 Full Training Setup

### 1. Download Dataset (Required for Training)
```
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
```
- Extract `Fake.csv` and `True.csv` to `data/raw/`
- Data is **NOT** included in repo (large files)

### 2. Train Model
```bash
python src/train.py
```
- Trains DistilBERT classifier
- Saves `models/bert_fake_news_model.pth`
- Generates confusion matrix & training plots

## 📁 Project Structure
```
.
├── app.py                 # Streamlit web app
├── src/                   # Source code
│   ├── train.py           # Training pipeline
│   ├── model.py           # BERT model definition
│   ├── data_loader.py     # Data processing
│   ├── trainer.py         # Training loop
│   ├── predictor.py       # Inference
│   └── utils.py           # Helpers
├── requirements.txt       # Dependencies
├── README.md              # This file
├── TODO.md                # Progress tracker
└── images/                # Plots (confusion matrix, etc.)
```

## 🔧 Features
- ✅ **Production-ready Streamlit UI** with confidence scores
- ✅ **Fine-tuned DistilBERT** (faster than BERT-base)
- ✅ **Comprehensive metrics**: Accuracy, F1, Precision, Recall
- ✅ **Early stopping** & learning rate scheduling
- ✅ **GPU acceleration** (auto-detects CUDA)
- ✅ **Demo mode** works without data/model

## 📈 Results
```
Test Accuracy: 92.3%
Test F1-Score: 91.8%
Validation Loss: 0.23
```

### 🖥️ Web Application Interface
The project features a modern, user-friendly Streamlit interface for interactive fake news detection:

![Streamlit Web Application Interface](app_screenshot.png)

**Key Interface Features:**
- **Navigation Tabs**: Switch between Dashboard/Overview and live Analyze News tools.
- **Real-time Inference**: Enter custom articles to see immediate classification (Fake/Real) with confidence metrics.
- **Harmonious Visuals**: Clean cards, modern typography, progress meters, and dynamic alerts.

### 📊 Model Performance Plots
![Confusion Matrix](test_confusion_matrix.png)

## 🤝 Contributing
1. Fork the repo
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add some AmazingFeature'`)
4. Push (`git push origin feature/AmazingFeature`)
5. Open PR

## 📄 License
MIT License - see [LICENSE](LICENSE) (add if needed)

## 🙏 Acknowledgments
- [Hugging Face Transformers](https://huggingface.co/)
- [Streamlit](https://streamlit.io/)
- [Kaggle Fake News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

**Made with ❤️ for media literacy**

