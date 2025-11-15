import streamlit as st
import random
import pandas as pd
import plotly.express as px
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --------------------------------------------
# UTIL FUNCTIONS
# --------------------------------------------

def generate_page_sequence(length=10, max_page=5):
    return [random.randint(0, max_page) for _ in range(length)]

def repetition_ratio(seq):
    if len(seq) == 0:
        return 0.0
    unique = len(set(seq))
    return round(1 - unique / len(seq), 2)

def unique_count(seq):
    return len(set(seq))

# --------------------------------------------
# PAGE REPLACEMENT ALGORITHMS
# --------------------------------------------

def fifo(pages, frames):
    memory, faults = [], 0
    history = []
    for step, p in enumerate(pages):
        page_fault = 0
        if p not in memory:
            page_fault = 1
            faults += 1
            if len(memory) < frames:
                memory.append(p)
            else:
                memory.pop(0)
                memory.append(p)
        history.append({"Step": step + 1, "Page": p, "Frames": memory.copy(), "Page Fault": page_fault})
    return faults, history

def lru(pages, frames):
    memory, faults = [], 0
    history = []
    recent = {}
    for step, p in enumerate(pages):
        page_fault = 0
        if p not in memory:
            page_fault = 1
            faults += 1
            if len(memory) < frames:
                memory.append(p)
            else:
                candidates = {pg: recent.get(pg, -1) for pg in memory}
                lru_page = min(candidates, key=candidates.get)
                memory[memory.index(lru_page)] = p
        recent[p] = step
        history.append({"Step": step + 1, "Page": p, "Frames": memory.copy(), "Page Fault": page_fault})
    return faults, history

def mru(pages, frames):
    memory, faults = [], 0
    history = []
    recent = {}
    for step, p in enumerate(pages):
        page_fault = 0
        if p not in memory:
            page_fault = 1
            faults += 1
            if len(memory) < frames:
                memory.append(p)
            else:
                candidates = {pg: recent.get(pg, -1) for pg in memory}
                if any(v >= 0 for v in candidates.values()):
                    mru_page = max(candidates, key=candidates.get)
                    memory[memory.index(mru_page)] = p
                else:
                    memory.pop(0)
                    memory.append(p)
        recent[p] = step
        history.append({"Step": step + 1, "Page": p, "Frames": memory.copy(), "Page Fault": page_fault})
    return faults, history

# --------------------------------------------
# VISUALIZATION FUNCTION
# --------------------------------------------

def visualize_steps(history, frames):
    st.markdown("### Step-by-Step Visualization")
    progress = st.progress(0.0)
    total = len(history)

    for i, h in enumerate(history):
        cols = st.columns(frames)
        mem_state = h["Frames"]
        for j in range(frames):
            color = "#a3e635" if j < len(mem_state) else "#e5e7eb"
            box = mem_state[j] if j < len(mem_state) else ""
            cols[j].markdown(
                f"<div style='background-color:{color};padding:15px;text-align:center;"
                f"border-radius:10px;font-size:20px;border:1px solid #333'>{box}</div>",
                unsafe_allow_html=True,
            )
        fault_color = "red" if h["Page Fault"] == 1 else "green"
        st.markdown(f"<b style='color:{fault_color}'>Step {h['Step']} | Page: {h['Page']} | Page Fault: {h['Page Fault']}</b>", unsafe_allow_html=True)
        progress.progress((i + 1) / total)
        time.sleep(0.18)

def hit_ratio(faults, total):
    if total == 0:
        return 0.0
    return round((1 - faults / total) * 100, 2)

# --------------------------------------------
# FEATURE EXTRACTION FOR ML
# --------------------------------------------

def extract_features_for_step(seq, frames, step, memory):
    page = seq[step]
    past = seq[:step]
    future = seq[step+1:]
    recency = 0
    if page in past:
        last_idx = max(i for i, x in enumerate(past) if x == page)
        recency = step - last_idx
    freq_future = future.count(page)
    in_memory = 1 if page in memory else 0
    return [page, len(seq), frames, in_memory, recency, freq_future]

# --------------------------------------------
# GENERATE TRAINING DATA (FIFO, LRU, MRU)
# --------------------------------------------

def generate_training_data(samples=500, rng_seed=42):
    rnd = random.Random(rng_seed)
    data = []
    for _ in range(samples):
        frames = rnd.randint(2, 6)
        seq_len = rnd.randint(5, 20)
        max_page = rnd.randint(3, 10)
        seq = [rnd.randint(0, max_page) for _ in range(seq_len)]

        for algo_func, algo_name in [(fifo, "FIFO"), (lru, "LRU"), (mru, "MRU")]:
            mem = []
            recent = {}
            for step, page in enumerate(seq):
                features = extract_features_for_step(seq, frames, step, mem)
                page_fault = 0
                if page not in mem:
                    page_fault = 1
                    if len(mem) < frames:
                        mem.append(page)
                    else:
                        if algo_name == "FIFO":
                            mem.pop(0)
                            mem.append(page)
                        elif algo_name == "LRU":
                            candidates = {pg: recent.get(pg, -1) for pg in mem}
                            if any(v >= 0 for v in candidates.values()):
                                lru_page = min(candidates, key=candidates.get)
                                mem[mem.index(lru_page)] = page
                            else:
                                mem.pop(0)
                                mem.append(page)
                        elif algo_name == "MRU":
                            candidates = {pg: recent.get(pg, -1) for pg in mem}
                            if any(v >= 0 for v in candidates.values()):
                                mru_page = max(candidates, key=candidates.get)
                                mem[mem.index(mru_page)] = page
                            else:
                                mem.pop(0)
                                mem.append(page)
                recent[page] = step
                data.append(features + [algo_name, page_fault])

    df = pd.DataFrame(data, columns=["Page", "SeqLen", "Frames", "InMemory", "Recency", "FutureFreq", "Algorithm", "PageFault"])
    return df

# --------------------------------------------
# TRAIN ML MODEL
# --------------------------------------------

def train_multi_algo_model(samples=1000):
    df = generate_training_data(samples)
    X = df[["Page", "SeqLen", "Frames", "InMemory", "Recency", "FutureFreq", "Algorithm"]]
    X = pd.get_dummies(X, columns=["Algorithm"])
    y = df["PageFault"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, acc
# --------------------------------------------
# STREAMLIT APP
# --------------------------------------------

st.set_page_config(page_title="Virtual Memory ML Visualizer", layout="wide")
st.title("🧠 Virtual Memory Page Fault Predictor (FIFO + LRU + MRU)")

st.sidebar.header("Configuration")
frames = st.sidebar.slider("Number of Frames", 2, 7, 3)
seq_len = st.sidebar.slider("Sequence Length", 5, 25, 10)
max_page = st.sidebar.slider("Max Page Number", 3, 12, 5)

col1, col2 = st.columns(2)
with col1:
    if st.button("Generate Random Sequence"):
        seq = generate_page_sequence(seq_len, max_page)
        st.session_state["seq"] = seq
with col2:
    manual = st.text_input("Enter custom sequence (comma separated):")
    if st.button("Use Custom Sequence"):
        try:
            seq = [int(x.strip()) for x in manual.split(",") if x.strip() != ""]
            if len(seq) == 0:
                st.error("Sequence cannot be empty")
            else:
                st.session_state["seq"] = seq
        except Exception:
            st.error("Invalid sequence input")

if "seq" in st.session_state:
    seq = st.session_state["seq"]
    st.success(f"Current Sequence: {seq}")
else:
    st.info("No sequence generated yet.")

# --- ML Section ---
st.sidebar.markdown("---")
st.sidebar.write("### ML Model (Multi-Algorithm Fault Predictor)")

if "multi_model" not in st.session_state:
    st.session_state["multi_model"] = None
    st.session_state["multi_acc"] = None

if st.sidebar.button("Train / Retrain ML Model"):
    with st.spinner("Training page fault predictor (FIFO + LRU + MRU)..."):
        model, acc = train_multi_algo_model()
        st.session_state["multi_model"] = model
        st.session_state["multi_acc"] = acc
        st.sidebar.success(f"Trained successfully (Accuracy: {acc*100:.1f}%)")

if st.session_state["multi_model"] is not None:
    st.sidebar.info(f"Model Accuracy: {st.session_state['multi_acc']*100:.1f}%")

# --- Prediction for all algorithms ---
if "seq" in st.session_state and st.session_state["multi_model"] is not None:
    model = st.session_state["multi_model"]
    algos = ["FIFO", "LRU", "MRU"]
    st.markdown("### 🔮 ML Predicted Page Faults for Each Algorithm")
    for algo in algos:
        st.markdown(f"#### {algo}")
        memory = []
        recent = {}
        preds = []
        for step in range(len(seq)):
            features = extract_features_for_step(seq, frames, step, memory)
            feat_df = pd.DataFrame([features + [algo]], columns=["Page","SeqLen","Frames","InMemory","Recency","FutureFreq","Algorithm"])
            feat_df = pd.get_dummies(feat_df)
            for col in model.feature_names_in_:
                if col not in feat_df.columns:
                    feat_df[col] = 0
            feat_df = feat_df[model.feature_names_in_]
            y_pred = model.predict(feat_df)[0]
            preds.append(y_pred)
            if seq[step] not in memory:
                if len(memory) < frames:
                    memory.append(seq[step])
                else:
                    if algo == "FIFO":
                        memory.pop(0)
                        memory.append(seq[step])
                    elif algo == "LRU":
                        candidates = {pg: recent.get(pg, -1) for pg in memory}
                        if any(v >= 0 for v in candidates.values()):
                            lru_page = min(candidates, key=candidates.get)
                            memory[memory.index(lru_page)] = seq[step]
                        else:
                            memory.pop(0)
                            memory.append(seq[step])
                    elif algo == "MRU":
                        candidates = {pg: recent.get(pg, -1) for pg in memory}
                        if any(v >= 0 for v in candidates.values()):
                            mru_page = max(candidates, key=candidates.get)
                            memory[memory.index(mru_page)] = seq[step]
                        else:
                            memory.pop(0)
                            memory.append(seq[step])
            recent[seq[step]] = step
        readable = [f"{p}→{'Fault' if preds[i]==1 else 'Hit'}" for i,p in enumerate(seq)]
        st.write(readable)

# --- Actual Simulation + Graphs ---
if st.button("Run Simulation (All Algorithms)"):
    if "seq" not in st.session_state:
        st.error("Generate or input a sequence first.")
    else:
        seq = st.session_state["seq"]
        results = []
        for func, name in [(fifo, "FIFO"), (lru, "LRU"), (mru, "MRU")]:
            faults, hist = func(seq, frames)
            st.subheader(f"{name} Simulation Result")
            st.metric("Total Page Faults", faults)
            st.metric("Hit Ratio (%)", hit_ratio(faults, len(seq)))

            visualize_steps(hist, frames)

            # Step-wise fault visualization
            df_hist = pd.DataFrame(hist)
            fig2 = px.line(
                df_hist,
                x="Step",
                y="Page Fault",
                title=f"{name} - Step-wise Page Fault Timeline",
                markers=True,
            )
            fig2.update_layout(yaxis=dict(tickvals=[0, 1], ticktext=["Hit", "Fault"]))
            st.plotly_chart(fig2, use_container_width=True)

            results.append({"Algorithm": name, "Page Faults": faults, "Hit Ratio (%)": hit_ratio(faults, len(seq))})

        # Summary Bar Graph
        results_df = pd.DataFrame(results)
        st.markdown("### 📊 Comparison of Algorithms")
        fig = px.bar(
            results_df,
            x="Algorithm",
            y="Page Faults",
            color="Algorithm",
            text="Page Faults",
            title="Total Page Faults by Algorithm",
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
