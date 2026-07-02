"""
models/sentiment_analyzer.py
------------------------------
PART 1 — FinBERT Sentiment Analyzer

Loads the pre-trained FinBERT model from HuggingFace and runs it
on every news article in your finsight.db, saving results to
the sentiment_scores table.

FinBERT is a BERT model already fine-tuned on financial news —
no training needed. It outputs one of three labels per headline:
  positive  : good news for the stock
  negative  : bad news for the stock
  neutral   : factual / no clear direction

First run downloads ~500MB of model weights from HuggingFace.
Subsequent runs use the cached copy — no re-download needed.
"""

import torch
from transformers import BertTokenizer, BertForSequenceClassification
from sqlalchemy.exc import IntegrityError
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.database import SessionLocal, NewsArticle, SentimentScore, init_db

# FinBERT model identifier on HuggingFace Hub
FINBERT_MODEL = "ProsusAI/finbert"

# Maps FinBERT's numeric output indices to human-readable labels
# FinBERT label order: 0=positive, 1=negative, 2=neutral
LABEL_MAP = {0: "positive", 1: "negative", 2: "neutral"}


def load_finbert():
    """
    Downloads (first time) and loads the FinBERT tokenizer and model.
    Uses CPU — GPU not required.
    """
    print("[FinBERT] Loading model from HuggingFace (downloads ~500MB first time) ...")
    tokenizer = BertTokenizer.from_pretrained(FINBERT_MODEL)
    model     = BertForSequenceClassification.from_pretrained(FINBERT_MODEL)
    model.eval()
    print("[FinBERT] Model loaded successfully.")
    return tokenizer, model


def score_text(text: str, tokenizer, model) -> dict:
    """
    Runs FinBERT on a single text string and returns the predicted
    sentiment label and confidence score.

    Returns: {"label": "positive"|"negative"|"neutral", "score": 0.0-1.0}
    """
    # Tokenize — truncate long headlines to 512 tokens (BERT's limit)
    inputs = tokenizer(
        text,
        return_tensors  = "pt",
        truncation      = True,
        max_length      = 512,
        padding         = True,
    )

    # Run inference — no gradients needed since we're not training
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1).squeeze()

    predicted_idx   = torch.argmax(probabilities).item()
    confidence      = probabilities[predicted_idx].item()
    label           = LABEL_MAP[predicted_idx]

    return {"label": label, "score": round(confidence, 4)}


def score_all_articles(batch_size: int = 32):
    """
    Scores every article in news_articles that doesn't already have
    a sentiment score, saving results to sentiment_scores.

    Uses batching to avoid running out of memory on large article sets.
    """
    tokenizer, model = load_finbert()

    session = SessionLocal()

    # Find articles not yet scored (LEFT JOIN equivalent in SQLAlchemy)
    scored_ids = {
        r[0] for r in session.query(SentimentScore.article_id).all()
    }

    articles = (
        session.query(NewsArticle)
        .all()
    )

    # Filter to only unscored articles
    to_score = [a for a in articles if a.id not in scored_ids]

    if not to_score:
        print("[FinBERT] All articles already scored. Nothing to do.")
        session.close()
        return 0

    print(f"\n[FinBERT] Scoring {len(to_score)} articles ...")
    print(f"          (Already scored: {len(scored_ids)}, Total: {len(articles)})")

    inserted  = 0
    skipped   = 0

    for i, article in enumerate(to_score, 1):
        # Use title + description combined for richer context
        # Fall back to just title if description is empty
        text = article.title
        if article.description and len(article.description.strip()) > 20:
            text = article.title + ". " + article.description[:300]

        try:
            result = score_text(text, tokenizer, model)
        except Exception as e:
            print(f"  [FinBERT] ERROR scoring article {article.id}: {e}")
            skipped += 1
            continue

        sentiment = SentimentScore(
            article_id   = article.id,
            symbol       = article.symbol,
            title        = article.title[:500],
            label        = result["label"],
            score        = result["score"],
            published_at = article.published_at,
        )

        session.add(sentiment)
        try:
            session.commit()
            inserted += 1
        except IntegrityError:
            session.rollback()
            skipped += 1

        # Progress update every 50 articles
        if i % 50 == 0:
            print(f"  Progress: {i}/{len(to_score)} scored ...")

    session.close()
    print(f"\n[FinBERT] Done. {inserted} articles scored, {skipped} skipped.")
    return inserted


def get_sentiment_summary(symbol: str) -> dict:
    """
    Returns a summary of sentiment scores for a given stock symbol.
    Useful for quick inspection and for the agents in Week 5.

    Returns: {
        symbol: str,
        total: int,
        positive: int,
        negative: int,
        neutral: int,
        sentiment_score: float   # -1.0 (very negative) to +1.0 (very positive)
    }
    """
    session = SessionLocal()
    try:
        rows = (
            session.query(SentimentScore)
            .filter(SentimentScore.symbol == symbol)
            .all()
        )

        if not rows:
            return {"symbol": symbol, "total": 0, "error": "No sentiment data found"}

        counts = {"positive": 0, "negative": 0, "neutral": 0}
        for row in rows:
            counts[row.label] += 1

        total = len(rows)

        # Composite sentiment score: +1 per positive, -1 per negative, 0 per neutral
        # Normalised to range -1.0 to +1.0
        raw_score     = (counts["positive"] - counts["negative"]) / total
        sentiment_score = round(raw_score, 3)

        return {
            "symbol"         : symbol,
            "total"          : total,
            "positive"       : counts["positive"],
            "negative"       : counts["negative"],
            "neutral"        : counts["neutral"],
            "sentiment_score": sentiment_score,   # -1 to +1
        }
    finally:
        session.close()


def print_sentiment_report():
    """
    Prints a sentiment summary for every symbol in the database.
    """
    session = SessionLocal()
    symbols = [r[0] for r in session.query(SentimentScore.symbol).distinct().all()]
    session.close()

    print(f"\n{'='*65}")
    print(f"  Sentiment Summary — all stocks")
    print(f"{'='*65}")
    print(f"  {'Symbol':<15} {'Total':<7} {'Pos':<6} {'Neg':<6} {'Neu':<6} {'Score':>8}")
    print(f"  {'-'*15} {'-'*7} {'-'*6} {'-'*6} {'-'*6} {'-'*8}")

    for symbol in sorted(symbols):
        s = get_sentiment_summary(symbol)
        if "error" not in s:
            bar = "▲" if s["sentiment_score"] > 0 else ("▼" if s["sentiment_score"] < 0 else "─")
            print(
                f"  {s['symbol']:<15} {s['total']:<7} "
                f"{s['positive']:<6} {s['negative']:<6} {s['neutral']:<6} "
                f"{s['sentiment_score']:>+7.3f} {bar}"
            )


if __name__ == "__main__":
    init_db()
    score_all_articles()
    print_sentiment_report()
