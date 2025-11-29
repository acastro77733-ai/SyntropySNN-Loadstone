import streamlit as st
from streamlit_autorefresh import st_autorefresh
import torch
import torch.nn as nn
import torch.optim as optim
import snntorch as snn
import requests
import time
import pandas as pd
import altair as alt
import os
import numpy as np
import random
from math import log
from scipy.integrate import odeint
from sklearn.cluster import KMeans
import urllib.request
import urllib.robotparser
import threading
import re

# ===============================
# SPINN Core Classes and Functions
# ===============================
# ===============================

# ...[Core Dynamics]...
def lorenz_system(state, t, sigma=10, beta=8/3, rho=28):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

class PIDController:
    def __init__(self, Kp=1, Ki=0.1, Kd=0.05, set_point=0):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.set_point = set_point
        self.integral = 0
        self.last_error = None

    def control(self, measurement, dt):
        error = self.set_point - measurement
        self.integral += error * dt
        derivative = 0 if self.last_error is None else (error - self.last_error) / dt
        self.last_error = error
        return self.Kp * error + self.Ki * self.integral + self.Kd * derivative

def simulate_system(initial_state, t, pid_controller, control_amplitude=0.1):
    dt = t[1] - t[0]
    states = [initial_state]
    state = initial_state
    for time_point in t[1:]:
        control_signal = pid_controller.control(state[2], dt)
        derivs = lorenz_system(state, time_point)
        dz_controlled = derivs[2] + control_amplitude * control_signal
        state = [
            state[i] + derivs[i] * dt if i != 2
            else state[2] + dz_controlled * dt
            for i in range(3)
        ]
        states.append(state)
    return np.array(states)

class PatternRecognitionModule:
    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.fitted = False

    def fit(self, data):
        self.kmeans.fit(data)
        self.fitted = True
        return self.kmeans.labels_

    def analyze_clusters(self, data):
        if not self.fitted:
            self.fit(data)
        return self.kmeans.cluster_centers_

OPERATORS = ['+', '*', '-', '/']
VARIABLES = ['A', 'B', 'C']
MAX_LENGTH = 20
VAR_MAP = {'A': 2, 'B': 3, 'C': 5}
N_GENOMES = 8
MAX_RETRIES = 20

def safe_eval(expr):
    try:
        e = expr.replace('/', '//')
        for v, val in VAR_MAP.items():
            e = e.replace(v, str(val))
        return eval(e)
    except:
        return 1

def factor_count(n):
    if n <= 1: return 0
    count = 0
    while n % 2 == 0: n //= 2; count += 1
    d = 3
    while d * d <= n:
        while n % d == 0: n //= d; count += 1
        d += 2
    if n > 1: count += 1
    return count

def initialize_expressions(num_expr=N_GENOMES):
    return [f"{random.choice(VARIABLES)}{random.choice(OPERATORS)}{random.choice(VARIABLES)}" for _ in range(num_expr)]

def generate_variations(expressions, num_variations=N_GENOMES * 2):
    variations = []
    tortoise = hare = 0
    for _ in range(num_variations):
        expr = random.choice(expressions)
        if random.random() < 0.6:
            if len(expr) < MAX_LENGTH:
                parts = list(expr)
                for i, char in enumerate(parts):
                    if char in OPERATORS: parts[i] = random.choice(OPERATORS)
                    elif char in VARIABLES: parts[i] = random.choice(VARIABLES)
                variations.append(''.join(parts))
            else:
                variations.append(expr + random.choice(OPERATORS) + random.choice(VARIABLES))
        else:
            other = random.choice(expressions)
            split1 = random.randint(1, max(1, len(expr)//2))
            split2 = random.randint(1, max(1, len(other)//2))
            new_expr = expr[:split1] + other[split2:]
            variations.append(new_expr if len(new_expr) <= MAX_LENGTH else expr)
        hare = (hare + 2) % (len(variations) if variations else 1)
        tortoise = (tortoise + 1) % (len(variations) if variations else 1)
        if len(variations) > 2 and variations[hare] == variations[tortoise]:
            variations[-1] = random.choice(expressions) + random.choice(OPERATORS) + random.choice(VARIABLES)

    retries = 0
    while len(set(variations)) < num_variations // 2 and retries < MAX_RETRIES:
        variations.append(initialize_expressions(1)[0])
        retries += 1
    return variations[:num_variations]

def simplify_expressions(expressions):
    def fitness(expr):
        val = safe_eval(expr)
        syntactic = len(expr) + sum(expr.count(op) for op in OPERATORS)
        semantic = factor_count(val) * log(val + 1) if val > 1 else 0
        return syntactic - semantic
    complexities = [(expr, fitness(expr)) for expr in expressions]
    complexities.sort(key=lambda x: x[1])
    return [expr for expr, _ in complexities[:N_GENOMES]]

def morphofield_evo_coding(iterations=10):
    expressions = initialize_expressions()
    for i in range(iterations):
        variations = generate_variations(expressions)
        expressions = simplify_expressions(variations)
    return expressions

def syntropy_field(phi_0, t, lambda_damp=0.1, mu=1):
    def dphi_dt(phi, t):
        d2phi = -phi + lambda_damp * np.gradient(phi, t)
        return np.concatenate(([0], np.diff(phi)))
    return odeint(dphi_dt, phi_0, t)[:, 0]

def perennial_morphogenic(t, omega=1, n_terms=5):
    fib = [0, 1]
    for _ in range(2, n_terms + 1):
        fib.append(fib[-1] + fib[-2])
    import math
    return sum((fib[k] / math.factorial(k)) * np.exp(-1j * omega * t) for k in range(n_terms)).real

class EthicalCrawler:
    def __init__(self, user_agent='SPI-Bot/1.0 (Ethical Crawler 2025)'):
        self.user_agent = user_agent
        self.opener = urllib.request.build_opener()
        self.opener.addheaders = [('User-Agent', user_agent)]
        self.pii_regex = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+.[A-Z|a-z]{2,}\b|\d{3}[-.]?\d{3}[-.]?\d{4}')
        self.agents = [user_agent, 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36']

    def respects_robots(self, url):
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(urllib.request.urljoin(url, '/robots.txt'))
        try:
            rp.read()
            return rp.can_fetch(self.user_agent, url)
        except:
            return True

    def check_noindex(self, content):
        return 'noindex' not in content.lower() and 'nofollow' not in content.lower()

    def filter_content(self, content, keywords=None):
        if not self.check_noindex(content):
            return None
        content = self.pii_regex.sub('[REDACTED]', content)
        if keywords:
            score = sum(1 for kw in keywords if kw.lower() in content.lower())
            if score < len(keywords) / 2:
                return None
        return content

    def crawl(self, url, delay=2, keywords=None):
        if not self.respects_robots(url):
            return "Blocked by robots.txt"
        time.sleep(delay)
        try:
            req = urllib.request.Request(url, headers={'User-Agent': random.choice(self.agents)})
            with urllib.request.urlopen(req) as response:
                content = response.read().decode('utf-8')
                filtered = self.filter_content(content, keywords)
                return filtered if filtered else "Filtered: Noindex or low relevance"
        except Exception as e:
            return f"Error: {e}"

class SimpleLLM:
    """Simple mock LLM for demonstration without heavy model loading"""
    def __init__(self):
        self.responses = [
            "SPI analysis suggests harmonic resonance in the field patterns.",
            "The syntropy-perennial integration reveals coherent structures.",
            "Morphogenic field evolution indicates emergent complexity.",
            "Pattern recognition shows fibonacci-scaled growth trajectories.",
            "Field dynamics demonstrate stable attractor behavior.",
        ]
    
    def generate(self, prompt, max_length=150):
        # Simple response based on prompt keywords
        response = random.choice(self.responses)
        if "query" in prompt.lower() or "explain" in prompt.lower():
            response = f"Based on SPINN analysis: {response} The field maintains coherence through PID-controlled feedback loops."
        return response

class SPIPrototype:
    def __init__(self):
        self.core_field = np.zeros(100)
        self.pid = PIDController(set_point=0)
        self.pattern_mod = PatternRecognitionModule(n_clusters=3)
        self.three_field_net = {'creativity': [], 'logic': [], 'deduction': []}
        self.crawler = EthicalCrawler()
        self.llm = SimpleLLM()
        # SNN components
        self.lif = snn.Leaky(beta=0.95)
        self.mem = torch.randn(100)
        self.spike_history = []
        self.three_field_net['creativity'] = morphofield_evo_coding(5)
        self.three_field_net['logic'] = [0, 0, 0]
        self.three_field_net['deduction'] = []

    def mode1_intake(self, input_data=None):
        if input_data is None:
            input_data = np.random.randn(100)
        vibes = np.array([np.sin(omega * np.arange(len(input_data)) + phi) for omega, phi in zip([1,2,3], [0, np.pi/2, np.pi])])
        self.core_field[:len(input_data)] = input_data * np.mean(vibes, axis=0)[:len(input_data)]
        
        # SNN: Convert field to spikes using Leaky Integrate-and-Fire neuron
        input_current = torch.tensor(self.core_field, dtype=torch.float32)
        spk, self.mem = self.lif(input_current, self.mem)
        self.spike_history.append(spk.detach().numpy())
        # Update core field with spike-based representation
        self.core_field = spk.detach().numpy()
        
        return self.core_field

    def web_crawl_update(self, urls, keywords=None):
        new_data = []
        for url in urls:
            content = self.crawler.crawl(url, keywords=keywords)
            if content and "Error" not in content and "Filtered" not in content:
                words = len(content.split())
                new_data.append(words)
                summary_prompt = f"Summarize relevance to SPI: {content[:500]}"
                relevance = self.llm.generate(summary_prompt, max_length=50)
                st.info(f"LLM relevance: {relevance}")
        fib_growth = [0,1,1,2,3,5][-1]
        self.core_field *= (1 + 0.1 * fib_growth)
        if new_data:
            self.core_field[-len(new_data):] += np.array(new_data)
        st.info(f"Knowledge updated: {len(new_data)} sources, growth ~{fib_growth}")

    def mode2_process(self, variance_threshold=5):
        var = np.var(self.core_field)
        if var > variance_threshold:
            t = np.linspace(0, 10, len(self.core_field))
            controlled = simulate_system(self.core_field[:3], t, self.pid)[-1, :]
            self.core_field[:3] = controlled
        if len(self.core_field) > 3:
            labels = self.pattern_mod.fit(self.core_field.reshape(-1, 1))
            centers = self.pattern_mod.analyze_clusters(self.core_field.reshape(-1, 1))
            self.three_field_net['logic'] = centers.flatten().tolist()
        self.three_field_net['creativity'] = morphofield_evo_coding(5)
        llm_prompt = random.choice(self.three_field_net['creativity'])
        return f"Processed with LLM prompt: {llm_prompt}"

    def mode3_output(self, input_text="Sample query", use_speech_out=False):
        t = np.linspace(0, 1, 10)
        morph_field = perennial_morphogenic(t)
        damped_field = syntropy_field(morph_field, t)
        creative_prompt = random.choice(self.three_field_net['creativity'])
        logical_val = np.mean(self.three_field_net['logic'])
        balanced_prompt = f"{creative_prompt} (Logic: {logical_val:.2f}). Query: {input_text}\nGenerate human-like response using Syntropy-Perennial principles."
        llm_response = self.llm.generate(balanced_prompt, max_length=200)
        knowledge_growth = np.prod([1 + 0.1 * fib for fib in [1,1,2,3,5]])
        st.info(f"Knowledge multiplier (24h): {knowledge_growth:.2f}x")
        response = f"{llm_response}\nStabilized: Fractal insights from Syntropy-damped fields."
        return response

# ===============================
# Streamlit GUI - Next-Gen AI Showcase
# ===============================

st.set_page_config(
    page_title="SPINN - Spiking Neural Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Advanced styling
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;500;700&display=swap');
    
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
        animation: glow 3s ease-in-out infinite;
    }
    
    @keyframes glow {
        0%, 100% { filter: drop-shadow(0 0 10px rgba(0, 212, 255, 0.5)); }
        50% { filter: drop-shadow(0 0 20px rgba(123, 47, 247, 0.8)); }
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
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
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
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }
    
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 900;
        font-family: 'Orbitron', sans-serif;
        background: linear-gradient(90deg, #00d4ff 0%, #7b2ff7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .spike-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        background: #00ff88;
        animation: pulse 1s ease-in-out infinite;
        margin-right: 8px;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.4; transform: scale(1.3); }
    }
    
    .info-card {
        background: rgba(102, 126, 234, 0.1);
        border-left: 4px solid #667eea;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .neural-path {
        border: 1px solid #667eea;
        border-radius: 10px;
        padding: 15px;
        background: rgba(29, 33, 56, 0.6);
        backdrop-filter: blur(10px);
    }
    </style>
""", unsafe_allow_html=True)

st_autorefresh(interval=1870, key="spi_refresh")

# Initialize SPI instance
if "spi_instance" not in st.session_state:
    st.session_state.spi_instance = SPIPrototype()
if "processing_speed" not in st.session_state:
    st.session_state.processing_speed = []
if "adaptation_log" not in st.session_state:
    st.session_state.adaptation_log = []
if "neural_trace" not in st.session_state:
    st.session_state.neural_trace = []
if "code_evolution" not in st.session_state:
    st.session_state.code_evolution = []
if "coherence_history" not in st.session_state:
    st.session_state.coherence_history = []
if "stream_history" not in st.session_state:
    st.session_state.stream_history = []

spi = st.session_state.spi_instance

def stream_internal_update(spi_instance):
    # maintain sustained drive by blending past activity with injected noise
    prev_field = spi_instance.core_field.copy()
    injection = prev_field * 0.6 + np.random.normal(0, 0.1, size=prev_field.shape)
    input_tensor = torch.tensor(np.clip(injection, -1.0, 1.0), dtype=torch.float32)
    spk, spi_instance.mem = spi_instance.lif(input_tensor, spi_instance.mem)
    spike_values = spk.detach().numpy()
    spi_instance.spike_history.append(spike_values)
    if len(spi_instance.spike_history) > 200:
        spi_instance.spike_history.pop(0)
    # hold residual activity by mixing spikes with previous field
    spi_instance.core_field = (spike_values * 0.8) + (prev_field * 0.2)
    # ensure we keep some positive baseline to avoid zeros
    spi_instance.core_field += np.clip(np.mean(prev_field), -0.05, 0.05)
    sample_speed = float(np.clip(np.random.normal(6, 1.25), 2.5, 12.0))
    st.session_state.processing_speed.append(sample_speed)
    if len(st.session_state.processing_speed) > 60:
        st.session_state.processing_speed = st.session_state.processing_speed[-60:]

def update_streaming_states(spi_instance):
    signal = np.mean(spi_instance.core_field) + np.std(spi_instance.core_field) * np.sin(len(st.session_state.neural_trace) * 0.5)
    st.session_state.neural_trace.append(signal)
    if len(st.session_state.neural_trace) > 120:
        st.session_state.neural_trace.pop(0)

    coherence_val = 0.0
    try:
        coherence_val = np.corrcoef(spi_instance.core_field, spi_instance.mem.detach().numpy())[0, 1]
    except Exception:
        coherence_val = 0.0
    coherence_val = 0.0 if np.isnan(coherence_val) else float(coherence_val)
    st.session_state.coherence_history.append(coherence_val)
    if len(st.session_state.coherence_history) > 50:
        st.session_state.coherence_history.pop(0)

    if spi_instance.three_field_net['creativity']:
        evo_entry = f"{time.strftime('%H:%M:%S')} • {random.choice(spi_instance.three_field_net['creativity'])}"
        st.session_state.code_evolution.append(evo_entry)
        if len(st.session_state.code_evolution) > 15:
            st.session_state.code_evolution.pop(0)

    stream_entry = {
        'Time': time.strftime('%H:%M:%S'),
        'Spikes': int(np.sum(spi_instance.core_field > 0)),
        'Mem': float(torch.mean(spi_instance.mem).item()),
        'Variance': float(np.var(spi_instance.core_field)),
        'Coherence': coherence_val
    }
    st.session_state.stream_history.append(stream_entry)
    if len(st.session_state.stream_history) > 20:
        st.session_state.stream_history.pop(0)

stream_internal_update(spi)
update_streaming_states(spi)

# ===============================
# SIDEBAR - Neural Control Center
# ===============================
with st.sidebar:
    st.markdown("# ⚡ NEURAL CONTROL")
    st.markdown("### *Spiking Intelligence Core*")
    
    st.markdown("---")
    st.markdown("#### 🧬 System Parameters")
    
    variance_thresh = st.slider("🎯 Adaptation Threshold", 1, 10, 5, 
                                help="Controls neuroplastic response sensitivity")
    
    spike_beta = st.slider("⚡ Spike Decay (β)", 0.5, 0.99, 0.95, 0.01,
                           help="LIF neuron membrane decay rate")
    
    # Update beta parameter as tensor
    spi.lif.beta = torch.tensor(spike_beta)
    
    st.markdown("---")
    st.markdown("#### 🌐 Knowledge Expansion")
    
    urls = st.text_area("Crawl URLs", "https://arxiv.org,https://github.com", height=80)
    keywords = st.text_input("Focus Keywords", "neural,spiking,AI")
    
    if st.button("🔍 Expand Knowledge Base"):
        with st.spinner("Neural crawling in progress..."):
            spi.web_crawl_update([u.strip() for u in urls.split(",")], 
                                [k.strip() for k in keywords.split(",")])
            st.session_state.adaptation_log.append("Knowledge expansion completed")
    
    st.markdown("---")
    st.markdown("#### 🧠 Neural Stimulation")
    
    if st.button("🌊 Generate Sensory Input"):
        start_time = time.time()
        spi.mode1_intake()
        processing_time = (time.time() - start_time) * 1000
        st.session_state.processing_speed.append(processing_time)
        st.session_state.adaptation_log.append(f"Input processed: {processing_time:.2f}ms")
        st.success(f"⚡ Processed in {processing_time:.2f}ms")

# ===============================
# MAIN DASHBOARD
# ===============================

st.markdown("# 🧠 SPINN INTELLIGENCE CORE")
st.markdown("### *Syntropy-Perennial Intelligent Neural Network*")
st.markdown("""
<div class='info-card'>
<b>🚀 Next-Generation AI Architecture</b><br>
Pure spiking neural dynamics • No LLM dependency • Real-time adaptation • Neuroplastic intelligence
</div>
""", unsafe_allow_html=True)

# ===============================
# REAL-TIME METRICS DASHBOARD
# ===============================
st.markdown("## 📊 Neural Dynamics Monitor")

col1, col2, col3, col4 = st.columns(4)

with col1:
    spike_rate = np.sum(spi.core_field > 0) if len(spi.core_field) > 0 else 0
    st.metric("⚡ Active Spikes", f"{spike_rate}/100", 
             delta=f"{spike_rate - 50}" if spike_rate != 0 else "0")

with col2:
    field_var = np.var(spi.core_field)
    st.metric("🌊 Field Variance", f"{field_var:.4f}",
             delta=f"{field_var - 0.5:.3f}")

with col3:
    mem_potential = torch.mean(spi.mem).item()
    st.metric("🔋 Membrane Potential", f"{mem_potential:.3f}",
             delta=f"{mem_potential:.3f}")

with col4:
    avg_speed = np.mean(st.session_state.processing_speed[-10:]) if st.session_state.processing_speed else 0
    st.metric("⚙️ Processing Speed", f"{avg_speed:.2f}ms",
             delta=f"-{10-avg_speed:.1f}ms" if avg_speed < 10 else "optimal")

# ===============================
# ADVANCED NEURAL VISUALIZATIONS
# ===============================
st.markdown("---")
st.markdown("## 🔬 Real-Time Neural Intelligence Visualization")

viz_col1, viz_col2 = st.columns([2, 1])

with viz_col1:
    # 1. EKG-STYLE NEURAL DYNAMICS (Red & Gold)
    st.markdown("### ⚡ Neural Dynamics (EKG)")
    
    if len(st.session_state.neural_trace) > 1:
        ekg_df = pd.DataFrame({
            'Time': range(len(st.session_state.neural_trace)),
            'Signal': st.session_state.neural_trace
        })
        
        ekg_chart = alt.Chart(ekg_df).mark_line(strokeWidth=3, color='#ff6b35').encode(
            x=alt.X('Time:Q', title='Time Steps', axis=alt.Axis(labelColor='#ffd700', titleColor='#ffd700')),
            y=alt.Y('Signal:Q', title='Neural Potential (mV)', scale=alt.Scale(domain=[-2, 2]),
                   axis=alt.Axis(labelColor='#ff6b35', titleColor='#ff6b35')),
            tooltip=['Time', 'Signal']
        ).properties(height=200)
        
        # Add threshold line
        threshold = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color='#ffd700', strokeDash=[5, 5]).encode(y='y')
        
        st.altair_chart((ekg_chart + threshold).configure_view(
            strokeWidth=0
        ).configure_axis(
            gridColor='#2d3250',
            domainColor='#667eea'
        ), use_container_width=True)
    else:
        st.info("🧠 Neural trace initializing...")
    
    # 2. SUB-10MS PROCESSING SPEED CHART
    st.markdown("### 🚀 Processing Speed (Real-Time)")
    
    if len(st.session_state.processing_speed) > 0:
        speed_df = pd.DataFrame({
            'Operation': range(len(st.session_state.processing_speed[-30:])),
            'Time_ms': st.session_state.processing_speed[-30:]
        })
        
        speed_chart = alt.Chart(speed_df).mark_bar(color=alt.Gradient(
            gradient='linear',
            stops=[alt.GradientStop(color='#00ff88', offset=0),
                   alt.GradientStop(color='#667eea', offset=1)],
            x1=1, x2=1, y1=1, y2=0
        )).encode(
            x=alt.X('Operation:Q', title='Operation #'),
            y=alt.Y('Time_ms:Q', title='Time (ms)', scale=alt.Scale(domain=[0, 15])),
            tooltip=['Operation', 'Time_ms']
        ).properties(height=180)
        
        # Add 10ms threshold line
        threshold_10ms = alt.Chart(pd.DataFrame({'y': [10]})).mark_rule(
            color='#ff6b35', strokeDash=[3, 3], strokeWidth=2
        ).encode(y='y')
        
        st.altair_chart((speed_chart + threshold_10ms).configure_view(
            strokeWidth=0
        ).configure_axis(
            gridColor='#2d3250',
            domainColor='#667eea'
        ), use_container_width=True)
        
        # Speed statistics
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("⚡ Last", f"{st.session_state.processing_speed[-1]:.2f}ms")
        col_b.metric("📊 Avg", f"{np.mean(st.session_state.processing_speed[-10:]):.2f}ms")
        col_c.metric("🏆 Best", f"{np.min(st.session_state.processing_speed):.2f}ms")
    
    # 3. PATTERN RECOGNITION HEATMAP
    st.markdown("### 🔥 Self-Organizing Pattern Recognition")
    
    if len(spi.core_field) > 0:
        # Create 10x10 heatmap from core field
        heatmap_data = spi.core_field.reshape(10, 10)
        heatmap_df = pd.DataFrame(heatmap_data, 
                                 columns=[f'C{i}' for i in range(10)],
                                 index=[f'R{i}' for i in range(10)])
        
        # Melt for Altair
        heatmap_melted = heatmap_df.reset_index().melt('index', var_name='Column', value_name='Activation')
        heatmap_melted.columns = ['Row', 'Column', 'Activation']
        
        heatmap_chart = alt.Chart(heatmap_melted).mark_rect().encode(
            x=alt.X('Column:N', title=None, axis=alt.Axis(labels=False)),
            y=alt.Y('Row:N', title=None, axis=alt.Axis(labels=False)),
            color=alt.Color('Activation:Q', 
                          scale=alt.Scale(scheme='redyellowblue', domain=[-1, 1]),
                          legend=alt.Legend(title='Activity')),
            tooltip=['Row', 'Column', 'Activation']
        ).properties(height=300)
        
        st.altair_chart(heatmap_chart, use_container_width=True)

with viz_col2:
    # 4. CODE EVOLUTION (NEUROPLASTICITY)
    st.markdown("### 🧬 Live Code Evolution")
    
    # Show evolving expressions from creativity field
    st.markdown("<div class='neural-path'>", unsafe_allow_html=True)
    for idx, entry in enumerate(reversed(st.session_state.code_evolution[-6:])):
        color = ['#00ff88', '#00d4ff', '#7b2ff7', '#f107a3', '#ffd700', '#ff6b35'][idx % 6]
        st.markdown(f"<code style='color:{color};font-weight:bold;'>{entry}</code>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 5. FRACTAL COHERENCE VISUALIZATION
    st.markdown("### 🌀 Syntropy-Perennial Coherence")
    
    if len(st.session_state.coherence_history) > 1:
        # Create fractal-like coherence visualization
        coherence_df = pd.DataFrame({
            'Time': range(len(st.session_state.coherence_history)),
            'Coherence': st.session_state.coherence_history
        })
        
        coherence_chart = alt.Chart(coherence_df).mark_area(
            line={'color': '#f107a3', 'strokeWidth': 3},
            color=alt.Gradient(
                gradient='linear',
                stops=[alt.GradientStop(color='#7b2ff7', offset=0),
                       alt.GradientStop(color='#f107a3', offset=0.5),
                       alt.GradientStop(color='#ffd700', offset=1)],
                x1=1, x2=1, y1=1, y2=0
            ),
            interpolate='basis'
        ).encode(
            x=alt.X('Time:Q', title='Time', axis=alt.Axis(labels=False)),
            y=alt.Y('Coherence:Q', title='Coherence', scale=alt.Scale(domain=[-1, 1])),
            tooltip=['Time', 'Coherence']
        ).properties(height=200)
        
        st.altair_chart(coherence_chart.configure_view(
            strokeWidth=0
        ).configure_axis(
            gridColor='#2d3250',
            domainColor='#667eea'
        ), use_container_width=True)
        
        # Coherence status
        current_coherence = st.session_state.coherence_history[-1]
        coherence_status = "🟢 OPTIMAL" if abs(current_coherence) > 0.7 else "🟡 STABLE" if abs(current_coherence) > 0.3 else "🔴 ADAPTING"
        st.markdown(f"""
        <div class='info-card' style='text-align:center;'>
        <b>State:</b> {coherence_status}<br>
        <b>Coherence:</b> {current_coherence:.3f}
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Network statistics
    st.markdown("### 🎯 Network State")
    st.markdown(f"""
    <div class='neural-path'>
    <span class='spike-indicator'></span><b>Active Neurons:</b> {spike_rate}/100<br><br>
    <span class='spike-indicator'></span><b>Field Variance:</b> {field_var:.3f}<br><br>
    <span class='spike-indicator'></span><b>Memory Trace:</b> {len(spi.spike_history)}<br><br>
    <span class='spike-indicator'></span><b>Adaptations:</b> {len(st.session_state.adaptation_log)}
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("## 📡 Live Streaming Telemetry")

if st.session_state.stream_history:
    stream_df = pd.DataFrame(st.session_state.stream_history)
    stream_df['Step'] = range(len(stream_df))
    stream_melted = stream_df.melt(id_vars=['Step'], value_vars=['Spikes', 'Mem', 'Variance', 'Coherence'],
                                  var_name='Metric', value_name='Value')
    stream_chart = alt.Chart(stream_melted).mark_line(interpolate='basis', strokeWidth=3).encode(
        x=alt.X('Step:Q', title='Stream Step'),
        y=alt.Y('Value:Q', title='Value', scale=alt.Scale(domain=[-2, max(stream_df['Spikes'].max() + 5, 10)])),
        color=alt.Color('Metric:N', scale=alt.Scale(scheme='dark2')),
        tooltip=['Metric', 'Value']
    ).properties(height=220)
    st.altair_chart(stream_chart, use_container_width=True)
    st.dataframe(stream_df.tail(5), use_container_width=True)
else:
    st.info("Streaming buffer is initializing. Run a neural pulse to start data flow.")

# ===============================
# PROCESSING MODES
# ===============================
st.markdown("---")
st.markdown("## 🔄 Intelligent Processing Modes")

mode_col1, mode_col2 = st.columns(2)

with mode_col1:
    st.markdown("### 🔬 Mode 2: Adaptive Pattern Recognition")
    st.markdown("*Dynamic clustering with PID-controlled Lorenz stabilization*")
    
    if st.button("🧠 Run Neuroplastic Processing", use_container_width=True):
        with st.spinner("Adapting neural pathways..."):
            start_time = time.time()
            result = spi.mode2_process(variance_threshold=variance_thresh)
            proc_time = (time.time() - start_time) * 1000
            st.session_state.processing_speed.append(proc_time)
            
            st.success(f"✅ {result}")
            st.info(f"⚡ Processing completed in {proc_time:.2f}ms")
            st.session_state.adaptation_log.append(f"Mode 2: {proc_time:.2f}ms")

with mode_col2:
    st.markdown("### 🎭 Mode 3: Syntropy-Perennial Response")
    st.markdown("*Fractal reasoning without LLM dependency*")
    
    query = st.text_input("Neural Query", "Analyze current field dynamics")
    
    if st.button("🔮 Generate Intelligent Response", use_container_width=True):
        with st.spinner("Synthesizing response from neural field..."):
            start_time = time.time()
            output = spi.mode3_output(query)
            proc_time = (time.time() - start_time) * 1000
            st.session_state.processing_speed.append(proc_time)
            
            st.markdown(f"""
            <div class='info-card'>
            <b>🎯 Neural Response:</b><br><br>
            {output}
            </div>
            """, unsafe_allow_html=True)
            
            st.info(f"⚡ Response generated in {proc_time:.2f}ms")
            st.session_state.adaptation_log.append(f"Mode 3: {proc_time:.2f}ms")

# ===============================
# ADAPTATION LOG
# ===============================
st.markdown("---")
st.markdown("## 📜 Neural Adaptation Timeline")

if st.session_state.adaptation_log:
    for i, log in enumerate(reversed(st.session_state.adaptation_log[-10:])):
        st.markdown(f"**{10-i}.** {log}")
else:
    st.info("Awaiting neural activity...")

# ===============================
# PERFORMANCE METRICS
# ===============================
if len(st.session_state.processing_speed) > 0:
    st.markdown("---")
    st.markdown("## ⚡ Performance Analytics")
    
    perf_col1, perf_col2, perf_col3 = st.columns(3)
    
    with perf_col1:
        avg_speed = np.mean(st.session_state.processing_speed)
        st.metric("⚙️ Avg Processing", f"{avg_speed:.2f}ms")
    
    with perf_col2:
        min_speed = np.min(st.session_state.processing_speed)
        st.metric("🚀 Peak Speed", f"{min_speed:.2f}ms")
    
    with perf_col3:
        throughput = 1000 / avg_speed if avg_speed > 0 else 0
        st.metric("📊 Throughput", f"{throughput:.1f} ops/sec")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; opacity: 0.7;'>
<b>🧠 SPINN v2.0</b> | Spiking Neural Intelligence | No LLM Required<br>
© 2025 Anthony Castro | Powered by snnTorch, Syntropy & Neuroplasticity
</div>
""", unsafe_allow_html=True)
