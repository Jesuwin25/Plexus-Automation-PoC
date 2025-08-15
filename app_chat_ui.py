import os, requests, streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Meet Insights Chat", layout="wide")
st.title("💬 Meet Insights (Chat)")

if "history" not in st.session_state:
    st.session_state.history = []  # list of {"role": "...", "content": "..."}

with st.sidebar:
    st.subheader("Filters")
    df = st.date_input("From", value=None)
    dt = st.date_input("To", value=None)
    ae = st.text_input("Organiser email (optional)")
    topk = st.slider("Top-K snippets", 6, 20, 12)

# show chat
for m in st.session_state.history:
    if m["role"] == "user":
        st.chat_message("user").markdown(m["content"])
    else:
        st.chat_message("assistant").markdown(m["content"])

prompt = st.chat_input("Ask something about your meetings…")
if prompt:
    # append user turn
    st.session_state.history.append({"role":"user", "content":prompt})
    st.chat_message("user").markdown(prompt)

    payload = {
        "messages": st.session_state.history,
        "date_from": str(df) if df else None,
        "date_to": str(dt) if dt else None,
        "account_email": ae or None,
        "k": topk,
    }
    res = requests.post(f"{API}/chat", json=payload, timeout=90).json()

    answer = res["answer"]
    st.session_state.history.append({"role":"assistant", "content":answer})
    st.chat_message("assistant").markdown(answer)

    with st.expander("Sources"):
        for i, c in enumerate(res.get("citations", [])[:8], start=1):
            line = f"[{i}] {c['title']} — {c['meeting_date']}"
            if c.get("source_url"):
                st.markdown(f"- {line}  \n  {c['source_url']}")
            else:
                st.markdown(f"- {line}")
