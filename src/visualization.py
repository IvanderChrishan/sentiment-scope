import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt

def create_sentiment_pie(sentiment_counts):
    return px.pie(names=list(sentiment_counts.keys()), values=list(sentiment_counts.values()), title="Sentiment Distribution")

def create_wordcloud(texts):
    all_text = ' '.join(texts)
    if len(all_text.split()) > 3:
        return WordCloud(width=800, height=400, background_color='black').generate(all_text)
    return None