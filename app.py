"""
Gradio interface for the Product Feedback Analyst agent.

    python app.py      ->  open http://localhost:7860
"""

import pandas as pd
import plotly.express as px
import gradio as gr

from feedback_agent import LLM_MODEL, MIN_EVIDENCE, FeedbackAnalyst

AUTO = "Auto-detect from my question"

agent = FeedbackAnalyst()
PRODUCTS = agent.tools.products
CHOICE_TO_ASIN = {f"{p['title'][:90]}  ({p['reviews']} reviews, {p['asin']})": p["asin"] for p in PRODUCTS}
choices = [AUTO] + list(CHOICE_TO_ASIN)


def theme_chart(themes):
    if not themes:
        return None
    df = pd.DataFrame(themes).sort_values("reviews")
    fig = px.bar(df, x="reviews", y="theme", orientation="h", color="status",
                 color_discrete_map={"ok": "#2b6cb0", "low evidence": "#a0aec0"},
                 text="reviews", title="Themes by number of reviews")
    fig.update_layout(height=120 + 55 * len(df), margin=dict(l=10, r=10, t=50, b=10),
                      yaxis_title=None, legend_title=None)
    return fig


def analyse(question, product_choice, min_evidence):
    if not question or not question.strip():
        raise gr.Error("Type a question first.")
    asin = CHOICE_TO_ASIN.get(product_choice)  # None means auto-detect

    result = agent.run(question.strip(), asin=asin, min_evidence=int(min_evidence))

    s = result["summary"]
    stars = s.get("star_counts", {})
    star_line = " · ".join(f"{k}★ {stars[k]}" for k in "54321" if k in stars)
    pct = lambda v: "n/a" if v is None else f"{v}%"
    scope = {"negative": "complaints (1–2★ or negative)", "positive": "praise (4–5★ and positive)",
             "all": "all star ratings"}[result.get("polarity", "negative")]
    header = (f"**Product:** {result['product']['title']}  \n"
              f"**Sample statistics** (the indexed review sample for this product, not all Amazon reviews):  \n"
              f"**Sample reviews:** {s['total']} | sample avg rating {s['avg_rating']} | "
              f"model sentiment: {s['negative']} negative, {s['mixed']} mixed, {s['positive']} positive  \n"
              f"**Stars:** {star_line} | satisfied (4–5★) {pct(s.get('satisfied_pct'))}, "
              f"moderate (3★) {pct(s.get('moderate_pct'))}, dissatisfied (1–2★) {pct(s.get('dissatisfied_pct'))}  \n"
              f"**Analysed:** {scope}")

    c = result["check"]
    if c["passed"]:
        check_md = (f"✅ **Check passed**: {c['themes_checked']} theme(s), each with its own heading, its "
                    f"verified review count and at least 3 verified citations; {c['cited_ids']} distinct IDs cited.")
        if c.get("used_template"):
            check_md += "  \n(The model's drafts failed the check twice, so the template report was used.)"
    else:
        check_md = "❌ **Check failed:**\n" + "\n".join(f"- {i}" for i in c["issues"])

    if result.get("excluded"):
        check_md += "  \n**Left out (insufficient evidence):** " + ", ".join(
            f"{e['theme']} ({e['verified_reviews']} verified)" for e in result["excluded"])

    trace_md = "\n".join(f"{n}. {t}" for n, t in enumerate(result["trace"], 1))
    return (header, result["report"], theme_chart(result["themes"]),
            pd.DataFrame(result["themes"]), pd.DataFrame(result["examples"]), check_md, trace_md)


with gr.Blocks(title="Product Feedback Analyst") as demo:
    gr.Markdown("# Product Feedback Analyst\n"
                "Ask why customers like or dislike a product. The agent pulls reviews, scores sentiment, "
                "groups complaints into themes, digs deeper into thin themes, and writes a report "
                "that cites review IDs.")
    gr.Markdown(f"**Indexed sample:** {sum(p['reviews'] for p in PRODUCTS):,} reviews across {len(PRODUCTS)} products"
                f" · **LLM:** `{LLM_MODEL}`")
    with gr.Row():
        with gr.Column(scale=3):
            question = gr.Textbox(label="Question", lines=2,
                                  placeholder="Why do customers dislike this ice maker?")
        with gr.Column(scale=2):
            product = gr.Dropdown(choices, value=AUTO, label="Product (optional)")
            min_ev = gr.Slider(3, 20, value=MIN_EVIDENCE, step=1,
                               label="Minimum reviews per theme before the agent digs deeper")
    run_btn = gr.Button("Analyse", variant="primary")

    header = gr.Markdown()
    with gr.Tabs():
        with gr.Tab("Report"):
            report = gr.Markdown()
        with gr.Tab("Themes"):
            chart = gr.Plot()
            themes_df = gr.Dataframe(wrap=True)
        with gr.Tab("Example reviews"):
            examples_df = gr.Dataframe(wrap=True)
        with gr.Tab("Agent steps"):
            check = gr.Markdown()
            trace = gr.Markdown()

    if PRODUCTS:
        gr.Examples(
            examples=[[f"Why do customers dislike the {PRODUCTS[0]['title'][:60]}?"],
                      ["What are the most common complaints about this product?"],
                      ["What do customers love about this product?"],
                      ["What are the strengths and weaknesses of this product?"]],
            inputs=[question],
        )

    run_btn.click(analyse, inputs=[question, product, min_ev],
                  outputs=[header, report, chart, themes_df, examples_df, check, trace])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
