import streamlit as st
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from src.data_processing import preprocess_text, analyze_sentiment, analyze_emotion
from datetime import datetime

st.set_page_config(page_title="SentimentScope", page_icon="📊", layout="wide")

st.title("📊 SentimentScope")
st.subheader("Advanced Sentiment, Emotion & Topic Analysis")

st.sidebar.header("Input Data")
option = st.sidebar.radio("Pilih Sumber", ["Upload CSV", "Masukkan Teks", "Contoh Data"])

texts = []
df = None

# Cache data loading untuk performa
@st.cache_data
def load_csv(file):
    return pd.read_csv(file)

if option == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type="csv")
    if uploaded_file:
        df = load_csv(uploaded_file)
        text_column = st.sidebar.selectbox("Kolom teks", df.columns)
        texts = df[text_column].astype(str).tolist()
        
elif option == "Masukkan Teks":
    text_input = st.sidebar.text_area("Teks", height=300)
    texts = [line.strip() for line in text_input.split("\n") if line.strip()]

elif option == "Contoh Data":
    texts = [
        "AI is revolutionizing the world in amazing ways!",
        "This service is terrible and frustrating.",
        "The movie was okay, nothing special.",
        "I absolutely love this new feature!",
        "Worst experience ever with customer support."
    ]

if texts and st.button("🚀 Analisis Sentimen, Emosi & Topik", type="primary"):
    with st.spinner("Menganalisis..."):
        results = []
        processed = [preprocess_text(t) for t in texts if t.strip()]
        
        for text in texts:
            sentiment, polarity = analyze_sentiment(preprocess_text(text))
            emotion, emotion_score = analyze_emotion(text)  # pakai teks asli
            results.append((sentiment, polarity, emotion, emotion_score))
        
        result_df = pd.DataFrame({
            "Original Text": texts[:len(results)],
            "Sentiment": [r[0] for r in results],
            "Polarity": [r[1] for r in results],
            "Emotion": [r[2] for r in results],
            "Emotion Score": [r[3] for r in results]
        })
        
        # Metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Total", len(results))
        col2.metric("Positif", result_df["Sentiment"].tolist().count("Positif"))
        col3.metric("Negatif", result_df["Sentiment"].tolist().count("Negatif"))
        
        # Tabs Layout
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "📈 Sentiment", "😊 Emotion", "📑 Topics", "☁️ Word Cloud", "📋 Detail", "📊 Trend"
        ])
        
        with tab1:
            st.subheader("Sentiment Distribution")
            fig = px.pie(result_df, names="Sentiment", title="Sentiment Breakdown")
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.subheader("Emotion Distribution")
            fig2 = px.histogram(result_df, x="Emotion", title="Emotion Frequency")
            st.plotly_chart(fig2, use_container_width=True)
        
        with tab3:
            st.subheader("Topic Modeling (LDA)")
            if len(processed) > 3:
                vectorizer = CountVectorizer(max_features=1000, stop_words='english')
                X = vectorizer.fit_transform(processed)
                lda = LatentDirichletAllocation(n_components=3, random_state=42)
                lda.fit(X)
                
                topics = []
                for idx, topic in enumerate(lda.components_):
                    top_words = [vectorizer.get_feature_names_out()[i] for i in topic.argsort()[-5:]]
                    topics.append({"Topic": f"Topic {idx+1}", "Words": ", ".join(top_words)})
                    
                    # Word Cloud per Topic
                    wc = WordCloud(width=600, height=300, background_color='black').generate(" ".join(top_words))
                    st.subheader(f"Topic {idx+1} Word Cloud")
                    fig_wc, ax = plt.subplots()
                    ax.imshow(wc)
                    ax.axis("off")
                    st.pyplot(fig_wc)
                
                topic_df = pd.DataFrame(topics)
                st.dataframe(topic_df, use_container_width=True)
        
        with tab4:
            st.subheader("Word Cloud")
            all_text = ' '.join(processed)
            if len(all_text.split()) > 3:
                wc = WordCloud(width=800, height=400, background_color='black').generate(all_text)
                fig, ax = plt.subplots()
                ax.imshow(wc)
                ax.axis('off')
                st.pyplot(fig)
        
        with tab5:
            st.subheader("Detail Hasil")
            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                "Download CSV",
                result_df.to_csv(index=False),
                f"sentiment_{datetime.now().strftime('%Y%m%d')}.csv",
                "text/csv"
            )
        
        with tab6:
            st.subheader("📊 Sentiment Trend Over Time")
            if df is not None and "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                trend_df = result_df.copy()
                trend_df["date"] = df["date"][:len(results)]
                fig_trend = px.line(
                    trend_df,
                    x="date",
                    y="Polarity",
                    color="Sentiment",
                    markers=True,
                    title="Sentiment Trend"
                )
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("Dataset tidak memiliki kolom 'date'.")
else:
    st.info("Pilih input di sidebar.")

st.caption("SentimentScope - Optimized & Ready for Deployment")
