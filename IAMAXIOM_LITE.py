import streamlit as st
from streamlit_autorefresh import st_autorefresh
import torch
import torch.nn as nn
import snntorch as snn
import time
import pandas as pd
import altair as alt
import numpy as np
import random

# ===============================
# SPINN LITE - Core SNN Only
# ===============================
# This is a simplified demo version showcasing basic Spiking Neural Network
# functionality WITHOUT the advanced Chaos-PID stabilization logic.
# Perfect for demonstrations and proof-of-concept testing.
# ===============================

class SimpleLLM:
    """Simple mock LLM for demonstration without heavy model loading"""
    def __init__(self):
        self.responses = [
            "SNN analysis suggests stable neural activity patterns.",
            "Pattern recognition reveals emerging network structures.",
            "Neural dynamics demonstrate adaptive behavior.",
            "Spike train analysis shows coherent temporal patterns.",
            "Network state indicates balanced excitation-inhibition.",
        ]
    
    def generate(self, prompt, max_length=150):
        # Simple response based on prompt keywords
        response = random.choice(self.responses)
        if "query" in prompt.lower() or "explain" in prompt.lower():
            response = f"Based on SNN analysis: {response} The network processes information through temporal spike coding."
        return response

class SPINNLite:
    """Lightweight Spiking Neural Network - Demo Version"""
    def __init__(self, n_neurons=100):
        self.n_neurons = n_neurons
        self.core_field = np.zeros(n_neurons)
        self.llm = SimpleLLM()
        
        # Basic SNN components
        self.lif = snn.Leaky(beta=0.95)
        self.mem = torch.randn(n_neurons)
        self.spike_history = []
        
        # Simple statistics
        self.spike_counts = []
        self.membrane_history = []

    def process_input(self, input_data=None):
        """Process sensory input through the spiking neural network"""
        if input_data is None:
            # Generate synthetic sensory input
            input_data = np.random.randn(self.n_neurons) * 0.5
        
        # Update core field
        self.core_field[:len(input_data)] = input_data
        
        # SNN: Convert field to spikes using Leaky Integrate-and-Fire neuron
        input_current = torch.tensor(self.core_field, dtype=torch.float32)
        spk, self.mem = self.lif(input_current, self.mem)
        
        # Track spike activity
        self.spike_history.append(spk.detach().numpy())
        if len(self.spike_history) > 200:
            self.spike_history.pop(0)
        
        # Update field with spike-based representation
        self.core_field = spk.detach().numpy()
        
        # Track statistics
        self.spike_counts.append(int(np.sum(spk.detach().numpy() > 0)))
        self.membrane_history.append(float(torch.mean(self.mem).item()))
        
        return self.core_field

    def generate_response(self, query="Sample query"):
        """Generate a response using the neural field state"""
        # Create prompt based on current neural state
        spike_rate = np.sum(self.core_field > 0) / len(self.core_field)
        mem_avg = torch.mean(self.mem).item()
        
        prompt = f"Neural state: {spike_rate:.2%} active, membrane: {mem_avg:.3f}. Query: {query}"
        response = self.llm.generate(prompt, max_length=200)
        
        return f"{response}\n\nNeural metrics: {spike_rate:.2%} spike rate, {mem_avg:.3f} avg membrane potential."

# ===============================
# Streamlit GUI - Lite Version
# ===============================

st.set_page_config(
    page_title="SPINN Lite - Demo Version",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Rajdhani:wght@300;500;700&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 50%, #0d1117 100%);
        color: #e6edf3;
        font-family: 'Rajdhani', sans-serif;
    }
    
    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif;
        background: linear-gradient(90deg, #00d4ff 0%, #7b2ff7 50%, #f107a3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border: none;
        border-radius: 12px;
        padding: 12px;
        font-weight: 700;
        font-family: 'Orbitron', sans-serif;
        color: white;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1e2139 0%, #2d3250 100%);
        padding: 20px;
        border-radius: 15px;
        border: 2px solid #667eea;
    }
    
    .info-card {
        background: rgba(102, 126, 234, 0.1);
        border-left: 4px solid #667eea;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .demo-badge {
        display: inline-block;
        background: #ff6b35;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 0.8em;
    }
    </style>
""", unsafe_allow_html=True)

st_autorefresh(interval=2000, key="spinn_lite_refresh")

# Initialize SPINN Lite instance
if "spinn_lite" not in st.session_state:
    st.session_state.spinn_lite = SPINNLite()
if "processing_times" not in st.session_state:
    st.session_state.processing_times = []
if "activity_log" not in st.session_state:
    st.session_state.activity_log = []
if "neural_signal" not in st.session_state:
    st.session_state.neural_signal = []

snn = st.session_state.spinn_lite

# Auto-update for live demo
def auto_update():
    """Automatic neural activity for demo purposes"""
    # Inject small random activity to keep network alive
    noise = np.random.normal(0, 0.3, size=snn.n_neurons)
    input_tensor = torch.tensor(noise, dtype=torch.float32)
    spk, snn.mem = snn.lif(input_tensor, snn.mem)
    
    # Update tracking
    signal = float(torch.mean(snn.mem).item())
    st.session_state.neural_signal.append(signal)
    if len(st.session_state.neural_signal) > 100:
        st.session_state.neural_signal.pop(0)

auto_update()

# ===============================
# SIDEBAR
# ===============================
with st.sidebar:
    st.markdown("# ⚡ SPINN LITE")
    st.markdown("<span class='demo-badge'>DEMO VERSION</span>", unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("#### 🧬 Basic Parameters")
    
    spike_beta = st.slider("⚡ Spike Decay (β)", 0.5, 0.99, 0.95, 0.01,
                           help="LIF neuron membrane decay rate")
    snn.lif.beta = torch.tensor(spike_beta)
    
    st.markdown("---")
    st.markdown("#### 🧠 Neural Actions")
    
    if st.button("🌊 Generate Input"):
        start_time = time.time()
        snn.process_input()
        processing_time = (time.time() - start_time) * 1000
        st.session_state.processing_times.append(processing_time)
        st.session_state.activity_log.append(f"Input processed: {processing_time:.2f}ms")
        st.success(f"⚡ Processed in {processing_time:.2f}ms")
    
    st.markdown("---")
    st.markdown("#### ℹ️ About LITE Version")
    st.info("""
    **This is a simplified demo** that includes:
    
    ✅ Basic Spiking Neural Network
    ✅ LIF neuron dynamics
    ✅ Real-time spike visualization
    ✅ Simple pattern recognition
    
    **Not included:**
    ❌ Chaos-PID stabilization
    ❌ Lorenz system dynamics
    ❌ Advanced web crawling
    ❌ Morphogenic evolution
    
    This proves the SNN concept works but isn't production-ready.
    """)

# ===============================
# MAIN DASHBOARD
# ===============================

st.markdown("# 🧠 SPINN LITE - DEMO VERSION")
st.markdown("### *Basic Spiking Neural Network - Proof of Concept*")
st.markdown("""
<div class='info-card'>
<b>🚀 Simplified Architecture</b><br>
Pure spiking neural dynamics • Lightweight demo • Real-time visualization • Educational showcase
</div>
""", unsafe_allow_html=True)

# ===============================
# METRICS
# ===============================
st.markdown("## 📊 Neural Activity Monitor")

col1, col2, col3, col4 = st.columns(4)

with col1:
    spike_rate = np.sum(snn.core_field > 0) if len(snn.core_field) > 0 else 0
    st.metric("⚡ Active Spikes", f"{spike_rate}/{snn.n_neurons}")

with col2:
    field_var = np.var(snn.core_field)
    st.metric("🌊 Field Variance", f"{field_var:.4f}")

with col3:
    mem_potential = torch.mean(snn.mem).item()
    st.metric("🔋 Membrane Potential", f"{mem_potential:.3f}")

with col4:
    avg_speed = np.mean(st.session_state.processing_times[-10:]) if st.session_state.processing_times else 0
    st.metric("⚙️ Avg Speed", f"{avg_speed:.2f}ms")

# ===============================
# VISUALIZATIONS
# ===============================
st.markdown("---")
st.markdown("## 🔬 Real-Time Visualization")

viz_col1, viz_col2 = st.columns([2, 1])

with viz_col1:
    # Neural Signal Trace
    st.markdown("### ⚡ Neural Membrane Potential")
    
    if len(st.session_state.neural_signal) > 1:
        signal_df = pd.DataFrame({
            'Time': range(len(st.session_state.neural_signal)),
            'Signal': st.session_state.neural_signal
        })
        
        signal_chart = alt.Chart(signal_df).mark_line(strokeWidth=3, color='#00d4ff').encode(
            x=alt.X('Time:Q', title='Time Steps'),
            y=alt.Y('Signal:Q', title='Membrane Potential'),
            tooltip=['Time', 'Signal']
        ).properties(height=250)
        
        st.altair_chart(signal_chart.configure_view(
            strokeWidth=0
        ).configure_axis(
            gridColor='#2d3250',
            domainColor='#667eea'
        ), use_container_width=True)
    
    # Spike Count History
    st.markdown("### 🔥 Spike Activity Over Time")
    
    if len(snn.spike_counts) > 1:
        spike_df = pd.DataFrame({
            'Step': range(len(snn.spike_counts)),
            'Spikes': snn.spike_counts
        })
        
        spike_chart = alt.Chart(spike_df).mark_bar(color='#7b2ff7').encode(
            x=alt.X('Step:Q', title='Processing Step'),
            y=alt.Y('Spikes:Q', title='Number of Spikes'),
            tooltip=['Step', 'Spikes']
        ).properties(height=200)
        
        st.altair_chart(spike_chart.configure_view(
            strokeWidth=0
        ).configure_axis(
            gridColor='#2d3250',
            domainColor='#667eea'
        ), use_container_width=True)

with viz_col2:
    # Network State
    st.markdown("### 🎯 Network State")
    st.markdown(f"""
    <div class='info-card'>
    <b>Active Neurons:</b> {spike_rate}/{snn.n_neurons}<br><br>
    <b>Field Variance:</b> {field_var:.3f}<br><br>
    <b>History Length:</b> {len(snn.spike_history)}<br><br>
    <b>Processing Ops:</b> {len(st.session_state.processing_times)}
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Activity Heatmap (5x5 for simplicity)
    st.markdown("### 🔥 Activity Heatmap")
    
    if len(snn.core_field) >= 25:
        heatmap_data = snn.core_field[:25].reshape(5, 5)
        heatmap_df = pd.DataFrame(heatmap_data)
        
        # Melt for Altair
        heatmap_melted = heatmap_df.reset_index().melt('index', var_name='X', value_name='Activity')
        heatmap_melted.columns = ['Y', 'X', 'Activity']
        
        heatmap_chart = alt.Chart(heatmap_melted).mark_rect().encode(
            x=alt.X('X:O', title=None, axis=alt.Axis(labels=False)),
            y=alt.Y('Y:O', title=None, axis=alt.Axis(labels=False)),
            color=alt.Color('Activity:Q', 
                          scale=alt.Scale(scheme='viridis'),
                          legend=None),
            tooltip=['X', 'Y', 'Activity']
        ).properties(height=200)
        
        st.altair_chart(heatmap_chart, use_container_width=True)

# ===============================
# INTERACTION
# ===============================
st.markdown("---")
st.markdown("## 💬 Neural Query Interface")

col_a, col_b = st.columns(2)

with col_a:
    st.markdown("### 🔬 Process Neural Input")
    
    if st.button("🧠 Run SNN Processing", use_container_width=True):
        with st.spinner("Processing through spiking network..."):
            start_time = time.time()
            snn.process_input()
            proc_time = (time.time() - start_time) * 1000
            st.session_state.processing_times.append(proc_time)
            
            st.success(f"✅ Neural processing completed")
            st.info(f"⚡ Processed in {proc_time:.2f}ms")
            st.session_state.activity_log.append(f"SNN processing: {proc_time:.2f}ms")

with col_b:
    st.markdown("### 💬 Generate Response")
    
    query = st.text_input("Your Query", "What patterns do you see?")
    
    if st.button("🔮 Get Neural Response", use_container_width=True):
        with st.spinner("Generating response from neural state..."):
            start_time = time.time()
            response = snn.generate_response(query)
            proc_time = (time.time() - start_time) * 1000
            st.session_state.processing_times.append(proc_time)
            
            st.markdown(f"""
            <div class='info-card'>
            <b>🎯 Response:</b><br><br>
            {response}
            </div>
            """, unsafe_allow_html=True)
            
            st.info(f"⚡ Generated in {proc_time:.2f}ms")
            st.session_state.activity_log.append(f"Response: {proc_time:.2f}ms")

# ===============================
# ACTIVITY LOG
# ===============================
st.markdown("---")
st.markdown("## 📜 Activity Log")

if st.session_state.activity_log:
    for i, log in enumerate(reversed(st.session_state.activity_log[-8:])):
        st.markdown(f"**{len(st.session_state.activity_log)-i}.** {log}")
else:
    st.info("No activity yet. Click a button to start!")

# ===============================
# PERFORMANCE STATS
# ===============================
if len(st.session_state.processing_times) > 0:
    st.markdown("---")
    st.markdown("## ⚡ Performance Statistics")
    
    perf_col1, perf_col2, perf_col3 = st.columns(3)
    
    with perf_col1:
        avg_speed = np.mean(st.session_state.processing_times)
        st.metric("⚙️ Average", f"{avg_speed:.2f}ms")
    
    with perf_col2:
        min_speed = np.min(st.session_state.processing_times)
        st.metric("🚀 Fastest", f"{min_speed:.2f}ms")
    
    with perf_col3:
        total_ops = len(st.session_state.processing_times)
        st.metric("📊 Total Ops", f"{total_ops}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; opacity: 0.7;'>
<b>🧠 SPINN LITE v1.0</b> - Demo Version<br>
Basic Spiking Neural Network • Proof of Concept • Not Production-Ready<br>
© 2025 | Powered by snnTorch
</div>
""", unsafe_allow_html=True)
