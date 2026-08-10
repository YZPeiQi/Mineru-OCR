<!-- source: mineru_out/12345/ocr/12345.md -->

# Memento: Fine-tuning LLM Agents without Fine-tuning LLMs

Huichi Zhou\*1,2, Yihang Chen\*2, Siyuan Guo3, Xue Yan4, Kin Hei Lee , Zihan Wang , Ka Yiu Lee2, Guchun Zhang2, Kun Shao2, Linyi Yang†2, and Jun Wang†1

1AI Centre, UCL, 2Huawei Noah's Ark Lab, UK, ³Jilin University, 4Institute of Automation, CAS

## Abstract

In this paper, we introduce a novel learning paradigm for Adaptive Large Language Model (LLM) agents that eliminates the need for fine-tuning the underlying LLMs. Existing approaches are often either rigid. relying on static, handcrafted reflection workflows, or computationally intensive, requiring gradient updates of LLM model parameters. In contrast, our method enables low-cost continual adaptation via memory-based online reinforcement learning. We formalise this as a Memory-augmented Markov Decision Process (M-MDP). equipped with a neural case-selection policy to guide action decisions. Past experiences are stored in an episodic memory, either differentiable or non-parametric. The policy is continually updated based on environmental feedback through a memory rewriting mechanism, whereas policy improvement is achieved through efficient memory reading (retrieval). We instantiate our agent model in the deep research setting, namely Memento, which attains top-1 on GAIA validation (87.88% Pass@3) and 79.40% on the test set. It reaches 66.6% F1 and 80.4% PM on the DeepResearcher dataset, outperforming the state-of-the-art training-based method, while case-based memory adds 4.7% to 9.6% absolute points on out-of-distribution tasks. Our approach offers a scalable and efficient pathway for developing generalist LLM agents capable of continuous, real-time learning without gradient updates, advancing machine learning towards open-ended skill acquisition and deep research scenarios. The code is available at https://github.com/Agent-on-the-Fly/Memento.

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/58da85062cea8e44c48da33e4cb22a871256dc6b007c424c87dd59413fff3b39.jpg)  
(a) Memento vs. Baselines on GAIA validation and test sets.

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/55c20f9ff2c6f3e9587ba0db3d887136eb7480baa50b7bc058ec81d172cbc81c.jpg)

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/1c49011f22db4c0dbd8f10e62977cf529e70eae9ea37051c9e71775fc6fa4114.jpg)  
(c) Continual learning curves across memory designs.

(b) Ablation study of Memento across benchmarks.  
![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/bb10592fe97b4880c1c619cf0fd74aa48c6c1c3c3e4873beaa0742c2acbee230.jpg)  
(d) Memento's accuracy improvement on OOD datasets.  
Figure 1: Overview of Memento evaluation across baselines, benchmarks, memory designs and generalisation.

## 1. Introduction

A Large Language Model (LLM) agent refers to a system that leverages one or more LLMs to autonomously perform complex tasks through interaction, reasoning, and decision making, often with access to external tools, memory, or environments (Christianos et al., 2023, Yang et al., 2025). Unlike passive LLMs that respond to prompts in isolation, LLM agents operate proactively and iteratively, guided by explicit goals. They are increasingly deployed as autonomous problem solvers (Choudhary et al., 2021, Wei et al., 2022, Yao et al., 2023) spanning various domains. Notable examples include deep research agents (OpenAI, 2025, Google, 2025, ByteDance, 2025), tool-enhanced execution systems (Li et al., 2025c, Zheng et al., 2025, Qian et al., 2025), and code generation agents (Cui et al., 2021, Guo et al., 2024, Grosnit et al., 2024, Guo et al., 2025), all of which demonstrate strong capabilities in complex scientific and engineering tasks.

Despite recent progress, current LLM agents typically follow two prevailing paradigms, each exhibiting fundamental limitations. The first approach builds specialised frameworks with fixed workflows and hardcoded reasoning, which work well for narrow tasks but lack flexibility. After deployment, such agents are static: they neither incorporate online information nor adapt to novel situations. The second paradigm focuses on updating the LLM itself through parameter tuning of underlying LLMs – via supervised fine-tuning or reinforcement learning – which allows for more flexible behaviour (Christianos et al., 2023, Shi et al., 2025) but comes at a high computational cost. These approaches are inefficient for continuous adaptation and online learning, impractical for agents deployed in open-ended scenarios. This observation raises a central research challenge towards generalist agents:

How can we build LLM agents that learn continuously from a changing environment without the prohibitive cost of fine-tuning the underlying LLMs?

Inspired by human memory mechanisms, we address this challenge by proposing a memory-based learning framework that enables continual adaptation without modifying the underlying LLMs. We observe that humans' performance steadily improves because each experience is (i) encoded as an episodic trace (Pritzel et al., 2017), (ii) distilled into abstract rules during sleep-dependent consolidation (Squire et al., 2015), (iii) selectively reinforced by dopamine-driven credit assignment (Glimcher, 2011), and (iv) retrieved through case- or analogy-based reasoning when similar problems arise (Ashley, 1992). Thus, instead of fine-tuning the base model, LLM agents leverage an external memory to store past trajectories – including successes and failures labels – and draw from similar past experiences to guide decision making. This approach aligns with the principles of case-based reasoning (CBR) (Aamodt and Plaza, 1994, Guo et al., 2024, 2025), a psychologically grounded learning strategy supported by evidence that humans often solve problems by recalling analogous past situations (Anderson, 2013, Ross, 1989). For example, in a deep research scenario, deep research agents that have previously succeeded on a web-based task can leverage their experience to solve never-seen and structurally similar tasks (Wiratunga et al., 2024). Our method offers a novel path to continual learning for deep research agents – efficient, generalizable, and inspired by how humans learn.

To this end, we introduce Memento, a non-parametric, learn-on-the-fly framework for CBR (Smyth and McClave, 2001, Hatalis et al., 2025), instantiated as a planner-executor architecture grounded in a memorybased Markov Decision Process (MDP). Memento comprises three principal components: (i) a planner, (ii) a tool-enabled executor, and (iii) a growing Case Bank that stores past trajectories as episodic memory. Instead of relying solely on the LLM's parametric memory, which is fixed after training, online case-based reasoning in Memento is implemented by storing rich episodic traces.

Our experiments are conducted on 4 benchmarks, where GAIA (Mialon et al., 2023) for long-horizon tool use, DeepResearcher (Zheng et al., 2025) for real-time web research, SimpleQA (Wei et al., 2024) for factual precision, and HLE (Phan et al., 2025) for long-tail academic reasoning. We use a planner-executor architecture with GPT-4.1 as the planner and o4-mini as the default executor (o3 for GAIA), instrumented with tools, namely Memento. We achieve top-1 on GAIA validation (87.88% Pass@3) and 79.40% on the private test leaderboard, and it reaches 66.6% F1 and 80.4% PM on the DeepResearcher dataset, outperforming the state-of-the-art training-based system, while case-based memory adds 4.7 to 9.6 absolute points on out-of-distribution tasks and yields 95.0% PM on SimpleQA. To our knowledge, we are the first to cast case-based continual learning for LLM agents, achieving the top-level performance on the GAIA benchmark thereby providing a principled framework for continual adaptation of Deep Research agents.

## 2. Related Work

We first review methods that equip LLMs with continual-learning capabilities. Then, we discuss approaches that augment agents with external tools and multi-agent coordination. Lastly, we introduce agent memory mechanisms, characterising design choices in representation, retrieval, and decay, and their implications for continual learning.

## 2.1. Continual-learning in LLM Agent Systems

Continual-learning strategies for LLM agents can be categorised into two camps. Parametric approaches (Zhu et al., 2025b,a) update the LLM through post-training (e.g., Reinforcement Learning (Wang et al., 2025)) or supervised fine-tuning (e.g., START (Li et al., 2025a)), achieving high task fidelity at the expense of considerable compute, data, and the danger of catastrophic forgetting (Li et al., 2024). It is often assumed that achieving the capability to solve complex reasoning problems requires substantial changes to the model's parameters, and therefore, full fine-tuning is widely applied during RL (Liu et al., 2025). However, when tackling long-horizon, complex tasks (Mialon et al., 2023, Phan et al., 2025), LLM agent systems must spend substantial time rolling out trajectories to gather training data, and they additionally depend on large volumes of human-annotated questions. Differently, non-parametric approaches freeze the LLM and attach an external memory to optimise the prompt construction process. Human intelligence relies heavily on memory systems, especially episodic memory, which supports learning from both successes and failures (Baddeley, 1983). Cognitive science suggests that such memories are segmented and selectively replayed to inform future decisions (Anderson et al., 1997, Khosla et al., 2023, Fountas et al., 2024). This inspired early AI paradigms like Case-Based Reasoning (CBR) (Francis and Ram, 1993). While modern Retrieval-Augmented Generation (RAG) systems (Lewis et al., 2020) share surface similarities with CBR, they typically query static document corpora and lack mechanisms for continual adaptation (Gao et al., 2023).

## 2.2. Tool-augmented LLM

Language agents increasingly incorporate external tools to overcome context limitations and computational bottlenecks. Prompt-based methods, including WebGPT (Nakano et al., 2021), embed tool calls directly in the generation trace. However, tackling long-horizon tasks often requires multi-hop tool calls. Therefore, recent works propose multi-agent pipelines, such as AutoGen (Wu et al., 2023), OWL (Camel-AI, 2025) and DeerFlow (ByteDance, 2025) to coordinate specialised agents via dialogue. To address long-horizon decisionmaking in dynamic, multi-turn interactions with external tool environments, Agentic Reinforcement Learning (Agentic RL) has emerged as a promising training paradigm. This approach shifts LLM training from static task-solving (e.g., math or code) to dynamic, agent-environment reasoning. Supervised Fine-tuning methods including Toolformer (Schick et al., 2023), API-Bench (Li et al., 2023), and GRPO-based optimisation (Wang et al., 2025, Qian et al., 2025, Feng et al., 2025) teach models when and how to invoke APIs, but require costly retraining and often assume a fixed, small toolset (e.g., Code and Search). However, without explicit planning, deciding when and which tools to invoke remains a major bottleneck for long-horizon tasks. We model planning as a stateful MDP with explicit memory for past cases. By bringing case-based reasoning into planning, the executor is steered toward strategic tool calls and consistently strong performance.

## 2.3. Agent Memory Mechanism

Recent work has centred on endowing LLM agents with explicit memory structures. A growing body of work (Camel-AI, 2025, Liang et al., 2025, Google, 2025, ByteDance, 2025) has shown that current LLM agents are designed for fixed environments, limiting their ability to evolve. While some efforts, such as ReAct-style agents and reflective prompting pipelines (Shinn et al., 2023, Yao et al., 2023) demonstrate improvement through feedback, they remain constrained by pre-defined heuristics and do not achieve true lifelong learning. DS-Agent (Guo et al., 2024) stabilises planning by mining prior Kaggle solutions and turning them into executable pipelines. Agent-K (Grosnit et al., 2024) adds structured memory and credit assignment to reuse past work, enabling end-to-end automation of Kaggle-style workflows. Furthermore, Agent-KB (Tang et al., 2025) and Alita (Qiu et al., 2025) construct shared knowledge bases and optimised toolsets for agentic problem-solving. However, most systems keep adding cases without selective curation, leading to the classic swamping problem where retrieval costs outweigh utility (Francis and Ram, 1993).

LLM agents are increasingly equipped with long-term memory that grows and adapts over time, allowing them to accumulate knowledge, recall prior context, and adjust behaviour based on experience. Memory-Bank (Zhong et al., 2024) couples retrieval with an Ebbinghaus-style forgetting schedule so older, low-utility items decay while user-relevant facts are reinforced. Building on this idea, SAGE (Liang et al., 2024) unifies reflection with an Ebbinghaus-based memory optimiser to support continual self-refinement. Mem0 (Chhikara et al., 2025) adopts a structured memory mechanism with explicit operations (ADD, UPDATE, DELETE, NOOP). A-MEM (Xu et al., 2025) maintains memory via a typological network. MemInsight (Salama et al., 2025) pushes further on semantics by augmenting raw memories with summaries and tags to aid retrieval. Several lines of work distil operational knowledge from interaction traces: ExpeL (Zhao et al., 2024) collects trajectories and converts them into reusable natural-language insights and rules; AutoGuide (Fu et al., 2024) compresses offline logs into concise, conditional, context-aware guidelines; and Agent Workflow Memory (Wang et al., 2024) induces frequently used subtask sequences as auxiliary skills. Finally, Agent-KB (Tang et al., 2025) and Alita (Qiu et al., 2025) construct shared knowledge bases and optimised toolsets to support agentic problem solving. Differently, we formulate planning as a memory-augmented MDP and learn a neural case-selection policy over an episodic case bank via online soft Q-learning, enabling continual adaptation without fine-tuning the underlying LLM parameters.

## 3. Methodology: Memory-Based MDP with Case-based Reasoning Policy

In this work, we integrate LLM agents with case-based reasoning, a classic problem-solving paradigm that solves new problems by learning from solutions to previously encountered similar problems. As such, LLM agents can achieve continuous improvement without parameter fine-tuning by learning from experiences stored in memory. To begin with, we model the sequential decision-making process of CBR agents as a Memory-Based Markov Decision Process (M-MDP) as below.

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/35f1d69445d6c578ed90a6d082994fd934c4a1bc783b7edf23d3116eecf871f6.jpg)  
Figure 2: A graphical model of memory-based Markov Decision Process.

Definition 3.1 (Memory-Based Markov Decision Process). A Memory-Based Markov Decision Process is a tuple $\langle s , \mathcal { A } , \mathcal { P } , \mathcal { R } , \gamma , \mathcal { M } \rangle$ , where S is the state space, A is the action space, $\mathcal { P } : \mathcal { S } \times \mathcal { A }  \Delta ( \mathcal { S } )$ is the transition dynamics, $\mathcal { R } : \mathcal { S } \times \mathcal { A }  \mathbb { R }$ is the reward function, $\gamma \in [ 0 , 1 )$ is the discount factor, and $\mathcal { M } = \left( \mathcal { S } \times \mathcal { A } \times \mathbb { R } \right) ^ { \ast }$ is the memory space.

The graphical model of M-MDP is illustrated in Figure 2. Note that the key difference from standard MDP is that we introduce a memory space as a set of past experiences. In the CBR agent setting, both state space and action space are defined as the set of all finite-length sequences over a predefined vocabulary V.

With the M-MDP formulation, the behaviour of the CBR agent can be formally described as follows. At timestep t, we maintain a case bank (i.e., the memory) $\boldsymbol { M } _ { t } = \left\{ \boldsymbol { c } _ { i } \right\} _ { i = 1 } ^ { N _ { t } }$ , with each case $c _ { i }$ a tuple $\left( { { s } _ { i } } , { { a } _ { i } } , { { r } _ { i } } \right)$ , and $N _ { t }$ the number of cases in the current case bank. Given the current state $s _ { t . }$ , the CBR agent first retrieves a case $c _ { t } \sim \mu ( \cdot \mid s _ { t } , M _ { t } )$ , and then reuses and adapts it via the LLM, i.e., $a _ { t } \sim p _ { \mathrm { L L M } } ( \cdot \mid s _ { t } , c _ { t } )$ . Here, $\mu$ denotes the case retrieval policy, whose implementation details will be presented later. Taking the action ${ { a } _ { t } } ,$ the CBR agent receives the reward $r _ { t } = \mathcal { R } \big ( s _ { t } , a _ { t } \big )$ and observes the next state $s _ { t + 1 } \sim \mathcal { P } \big ( \cdot | s _ { t } , a _ { t } \big )$ . The CBR agent also retains the new case in the case bank, i.e., $M _ { t + 1 } = M _ { t } \cup \left\{ \left( s _ { t } , a _ { t } , r _ { t } \right) \right\}$ . In this way, we can define the overall policy of the CBR agent as below.

Definition 3.2 (Case-Based Reasoning Agent). A Case-Based Reasoning Agent is an agent that makes decisions based on both the current state and a finite memory of past experiences. Formally, let $s \in { \mathcal { S } }$ denote the current state; $M \in \mathcal M$ denote the current case bank, consisting of past cases $c ; a \in { \mathcal { A } }$ denote the action; $\mu ( \boldsymbol { c } \mid s , M )$ denote a case retrieval policy, assigning a probability distribution over M given the current state s; $p _ { L L M } ( a \mid s , c )$ denote the action likelihood of a large language model (LLM) conditioned on the current state s and a retrieved case $c \in M$ . Then, the overall policy π of a CBR agent is defined as:

$$
\pi ( a | s , M ) = \sum _ { c \in M } \mu ( c | s , M ) p _ { L L M } ( a | s , c ) .\tag{1}
$$

Overall, the trajectory τ of the CBR agent can be described as: $\tau = \{ M _ { 0 } , s _ { 0 } , c _ { 0 } , a _ { 0 } , r _ { 0 } , M _ { 1 } , s _ { 1 } , c _ { 1 } , a _ { 1 } , r _ { 1 } , \cdots \}$ . The

probability of sampling the trajectory τ can be modelled as:

$$
p ( \tau ) = \prod _ { t = 0 } ^ { T - 1 } \underbrace { \mu ( c _ { t } \mid s _ { t } , M _ { t } ) } _ { \mathrm { ( 1 ) ~ R e t r i e w e } } \underbrace { p _ { \mathrm { L I M } } ( a _ { t } \mid s _ { t } , c _ { t } ) } _ { \mathrm { ( 2 ) ~ R e u s e 8 R e v i s e } } \underbrace { \mathbb { I } [ r _ { t } = \mathcal { R } ( s _ { t } , a _ { t } ) ] } _ { \mathrm { ( 3 ) ~ E v a l u a t i o n } } \underbrace { \mathbb { I } [ M _ { t + 1 } = M _ { t } \cup ( s _ { t } , a _ { t } , r _ { t } ) ] } _ { \mathrm { ( 4 ) ~ R e t a i n } } \underbrace { \mathcal { P } ( s _ { t + 1 } \mid s _ { t } , a _ { t } ) } _ { \mathrm { ( 5 ) ~ T r a n s i o n } } ,\tag{2}
$$

where I(·) is the indicator function, assigning probability 1 if the condition holds and 0 otherwise, modelling the deterministic reward function and memory update, and T denotes the maximum trajectory length. Note that the reward function and memory update can also be probabilistic in some specific cases, which we leave as future work. Among them, (1) Retrieve, (2) Reuse and Revise, and (4) Retain describe the agent behaviour; (3) Evaluation and (5) Transition model the environment dynamics.

Soft Q-Learning for CBR Agent. To optimise the CBR policy π in Eq. (1), we aim to learn the case retrieval policy $\mu$ with the LLM component $p _ { \mathrm { L L M } }$ fixed. In this context, the "action" of $\mu$ is to select a case $c = ( s , a , r )$ from the case bank M. To optimise it while encouraging diversity in retrieved cases, we apply the maximum entropy RL framework (Haarnoja et al., 2018) and derive the following optimisation objective:

$$
J ( \pi ) = \mathbb { E } _ { \tau \sim p } \left[ \sum _ { { t = 0 } } ^ { T - 1 } \left[ \mathcal { R } ( s _ { t } , a _ { t } ) + \alpha \mathcal { H } \left( \mu \left( \cdot | s _ { t } , M _ { t } \right) \right) \right] \right] ,\tag{3}
$$

where H denotes the entropy, and α denotes the hyper-parameter of the entropy weight in the final reward. Under this framework, the value function can be defined as:

$$
V ^ { \pi } ( s _ { t } , M _ { t } ) = \sum _ { c \in M _ { t } } \mu ( c | s _ { t } , M _ { t } ) [ Q ^ { \pi } ( s _ { t } , M _ { t } , c ) - \alpha \log \mu ( c | s _ { t } , M _ { t } ) ] .\tag{4}
$$

Also, the Q value function for taking an "action" (i.e., selecting a case), given a state, can be defined as:

$$
Q ^ { \pi } ( s _ { t } , M _ { t } , c _ { t } ) = \mathbb { E } _ { a \sim p _ { \mathrm { L I M } } ( \cdot | s _ { t } , c _ { t } ) , s _ { t + 1 } \sim \mathcal { P } ( \cdot | s _ { t } , a _ { t } ) } \left[ \mathcal { R } ( s _ { t } , a _ { t } ) + \gamma V ^ { \pi } ( s _ { t + 1 } , M _ { t + 1 } ) \right] ,\tag{5}
$$

where $M _ { t + 1 }$ denotes the updated memory after $\left( { { s _ { t } } , { a _ { t } } , { r _ { t } } } \right)$ is added. Let $\begin{array} { r } { d ^ { \pi } ( s , M ) = \sum _ { t = 0 } ^ { \infty } \gamma ^ { t - 1 } \mathbb { P } ( s _ { t } = s , M _ { t } = } \end{array}$ M) denote the discounted visitation frequency of $( s , M )$ under π. The expected value function objective is then defined as:

$$
J ( \pi ) = \mathbb { E } _ { ( s , M ) \sim d ^ { \pi } } \left[ V ^ { \pi } ( s , M ) \right] = \mathbb { E } _ { ( s , M ) \sim d ^ { \pi } } \Bigg [ \sum _ { c \in M } \mu ( c | s , M ) \left[ Q ^ { \pi } ( s , M , c ) - \alpha \log \mu ( c | s , M ) \right] \Bigg ] .\tag{6}
$$

Then, we can derive the closed-form solution of the optimal retrieval policy as a softmax over the optimal Q value:

$$
\mu ^ { * } ( c | s , M ) = \frac { \exp ( Q ^ { * } ( s , M , c ) / \alpha ) } { \sum _ { c ^ { \prime } \in M } \exp ( Q ^ { * } ( s , M , c ^ { \prime } ) / \alpha ) } .\tag{7}
$$

The detailed derivation can be found in Appendix $\mathrm { A } .$ In this way, we can derive the optimal retrieval policy by learning the Q-function Q, which can be achieved by the temporal difference (TD) learning in soft Q-learning (Haarnoja et al., 2017) as:

$$
Q ( s _ { t } , M _ { t } , c _ { t } ) \gets Q ( s _ { t } , M _ { t } , c _ { t } ) + \eta \left[ r _ { t } + \gamma \alpha \log \sum _ { c ^ { \prime } \in M _ { t + 1 } } \exp { ( Q ( s _ { t + 1 } , M _ { t + 1 } , c _ { t + 1 } ) ) } - Q ( s _ { t } , M _ { t } , c _ { t } ) \right] ,\tag{8}
$$

where η denotes the learning rate. Next, we provide a simpler way to learn the Q-function by learning a similarity kernel over states.

Algorithm 1 Fine-tuning CBR agent with soft Q-learning and state similarity   
Require: Kernel network parameters $\theta ,$ LLM policy $p _ { \mathrm { L L M } } .$ entropy weight $\alpha ,$ discount factor $\gamma ,$ learning   
rate η, target-network update period $K ,$ averaging weight $\beta ,$ initial case bank $M _ { 0 } = \emptyset$ , initial episodic   
memory $\mathcal { D } = \varnothing$ and initial replay buffer $\boldsymbol { B } = \boldsymbol { \emptyset }$   
1: Initialize target retrieval network $\bar { \theta }  \theta$   
2: for timestep $t = 0 , 1 , 2 , \ldots$ do   
3: Retrieve: Sample case $c _ { t } \sim \mu _ { \theta } ( \cdot \mid s _ { t } , M _ { t } )$ Memory Reading, following Eq. (7) and Eq. (9)   
4: Reuse & Revise: Sample action $a _ { t } \sim p _ { \mathrm { L L M } } ( \cdot \mid s _ { t } , c _ { t } )$   
5: Execute $a _ { t }$ and observe reward $r _ { t }$ and next state $s _ { t + 1 }$   
6: Retain: $M _ { t + 1 } = M _ { t } \cup \left\{ \left( s _ { t } , a _ { t } , r _ { t } \right) \right\}$   
7: Store transition $\left( { { s _ { t } } , { c _ { t } } , { r _ { t } } , { s _ { t + 1 } } , { M _ { t + 1 } } } \right)$ in $\boldsymbol { B }$   
8: Append Episodic $\operatorname { M e m o r y } \mathcal { D } \gets \mathcal { D } \cup \{ ( s _ { t } , c _ { t } , Q _ { t } ) \}$ Memory Writing   
9: Sample mini-batch $\{ ( s _ { i } , c _ { i } , r _ { i } , s _ { i } ^ { \prime } , M _ { i } ^ { \prime } ) \} \sim \mathcal { B }$   
10: $\theta  \theta - \eta \ \nabla _ { \theta } \mathcal { L } _ { i }$ ▶ Following Eq. (10)   
11: if t mod $K = 0$ then Update target network   
12: $\bar { \theta }  \beta \bar { \theta } + ( 1 - \beta ) \theta$   
13: end if   
14: end for

Enhance Q-Learning Based on State Similarity. As in Eq. (8), we can learn the Q function from scratch via TD learning. However, directly learning the Q function is challenging due to complex state and case descriptions in the form of natural language. To this end, we propose to approximate the Q value via kernel-based estimation, following episodic control (EC) algorithms (Pritzel et al., 2017). Specifically, we maintain an episodic memory $\mathcal { D } = \{ ( s , c , Q ) \}$ , including the state, the retrieved case, and the Q value of each interaction. Then, we approximate the Q function via a kernel network $k _ { \theta } ( \cdot , \cdot )$ , parametrised by θ:

$$
Q _ { \mathrm { E C } } ( s , M , c ; \theta ) = \sum _ { ( s ^ { \prime } , c ^ { \prime } , Q ^ { \prime } ) \in \mathcal { D } _ { c } } \frac { k _ { \theta } ( s , s ^ { \prime } ) Q ^ { \prime } } { \sum _ { ( \hat { s } , \hat { c } , \hat { Q } ) \in \mathcal { D } _ { c } } k _ { \theta } ( s , \hat { s } ) } ,\tag{9}
$$

where $\mathcal { D } _ { c } = \{ ( s _ { i } , c _ { i } , Q _ { i } ) \in \mathcal { D } : c _ { i } = c \}$ denotes the past interactions stored in the episodic memory $\mathcal { D }$ with the same retrieved case c. By substituting Eq. (9) in Eq. (8), we can learn the Q function by optimising the kernel parameter θ via TD learning, i.e.,

$$
\mathcal { L } ( \theta ) = \mathbb { E } _ { ( s , c , r , s ^ { \prime } , M , M ^ { \prime } ) } \Biggl [ \Biggl ( Q _ { \mathrm { E C } } ( s , M , c ; \theta ) - [ r + \gamma \alpha \log \sum _ { c ^ { \prime } \in M ^ { \prime } } \exp ( Q _ { \mathrm { E C } } ( s ^ { \prime } , M ^ { \prime } , c ^ { \prime } ; \bar { \theta } ) ) ] \Biggr ) ^ { 2 } \Biggr ] ,\tag{10}
$$

where $\bar { \theta }$ denotes the target kernel network, $s ^ { \prime }$ denotes the next state and $M ^ { \prime } = M \cup \{ c \}$ denotes the updated case bank. More specifically, we provide the gradient of the TD learning loss with respective of θ as:

$$
\nabla _ { \theta } \mathcal { L } ( \theta ) = 2 \mathbb { E } _ { ( s , c , r , s ^ { \prime } , M , M ^ { \prime } ) } \Bigg [ \left( f _ { \theta } ( s , c ) - y \right) \sum _ { i \in \mathcal { D } _ { c } } w _ { i } ( s , c ; \theta ) \left( Q _ { i } - f _ { \theta } ( s , c ) \right) \nabla _ { \theta } \log k _ { \theta } ( s , s _ { i } ) \Bigg ] ,\tag{11}
$$

where $\begin{array} { r } { w _ { i } = \frac { k _ { \theta } ( s , s _ { i } ) } { \sum _ { s _ { j } \in \mathcal { D } _ { c } } k _ { \theta } ( s , s _ { j } ) } , f _ { \theta } ( s , c ) = \sum _ { ( s _ { i } , Q _ { i } ) \in \mathcal { D } _ { c } } w _ { i } Q _ { i } } \end{array}$ , and y = r + γα log $\textstyle \sum _ { c ^ { \prime } \in M ^ { \prime } } \exp \bigl ( f _ { \bar { \theta } } ( s ^ { \prime } , c ^ { \prime } ) \bigr )$

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/11b0e7513889651645d2739b02ecca217078d932fff24040d7eb0ae696400ee2.jpg)  
Figure 3: The architecture of Memento with parametric memory. Memento is instantiated as a planner-executor framework alternating between Case-Based Planning (Stage 1) and Tool-Based Execution (Stage 2). The planner is an LLM-based CBR agent enhanced by a Case Memory module that supports both Write, which records new cases and online refines the Q-function, and Read, which retrieves cases via the learned retrieval policy for adaptive case selection. The executor is an LLM-based MCP client that invokes external tools hosted on the MCP servers through the MCP protocol.

## 4. Implementation: Deep Research Agent

We implement stateful prompt engineering via M-MDP methodology (§ 3) in Deep Research scenarios (Huang et al., 2025), where agents must solve complex, long-horizon tasks by iteratively interacting with their environment, invoking external tools, retrieving information from external sources, and processing heterogeneous data for dynamic reasoning. As illustrated in Figure 3, Memento alternates between two core stages: Case-Based Planning and Tool-Based Execution.

## 4.1. Framework

To address the challenges of long-horizon reasoning, Memento follows the plan-and-act paradigm (Erdogan et al., 2025), where the planner and executor operate in an alternating loop to iteratively advance task completion. For effective coordination, Memento integrates three memory modules:Case Memory (vectorised storage of prior cases for high-level planning), Subtask Memory (text-based storage of active subtasks and their results), and Tool Memory (text-based logs of tool interactions for each subtask).

In the planning stage, Planner, instantiated as an LLM-driven CBR agent, receives the task instruction and queries the case memory for relevant case triplets $( s _ { i } , a _ { i } , r _ { i } ) _ { i = 1 } ^ { K }$ , where $s _ { i }$ is the task, $a _ { i }$ is the plan, $r _ { i }$ indicates success, and K is the retrieval count. This process is supported by a Case Memory module, which retrieves relevant experiences from a case bank through either a similarity-based retriever or online-updating Q-function, thus enabling the planner to leverage both parametric and non-parametric memory as priors. The retrieved cases are concatenated with the current task instruction to form the prompt, guiding the LLM to generate a plan for each subtask. Once the initial task is decomposed, a Subtask Memory module orchestrates the interaction between the planner and executor, recording generated subtasks and their execution outcomes. After each iteration, the planner uses the accumulated execution history to assess task completion. If the task is unfinished, the planner replans based on updated context; otherwise, the final result is returned, and the case memory is updated with new experiences only upon task completion.

The execution stage is managed by an Executor, powered by a general-purpose LLM, which is responsible for executing each subtask as an autonomous episode (Sumers et al., 2023) using the MCP protocol. Unlike prior agents (Zheng et al., 2025, Weng et al., 2025), Memento's executor supports rich reasoning and flexible tool composition. For each subtask, the executor consults the tool memory, determines the appropriate tool invocation, and updates the results.which operates as a Model Context Protocol $\left( \mathrm { M C P } \right) ^ { 1 }$ client. The executor reads pending subtasks from the subtask memory, accesses relevant history from a Tool Memory (scoped per subtask), and determines whether to invoke an external tool or return a result. MCP serves as a standardised, model-agnostic interface, enabling flexible coordination with diverse external tools and data sources. By unifying access under a single protocol layer, Memento can seamlessly integrate dynamic reasoning and compositional tool use across multiple domains.

## 4.2. Case Memory Management

The case memory is an online-growing case bank $M _ { t }$ operated with Write and Read operations, available in non-parametric and parametric variants. In the non-parametric setting, Write simply appends $\left( { { s _ { t } } , { a _ { t } } , { r _ { t } } } \right)$ , and Read retrieves cases by similarity for computational efficiency. In the parametric setting, Write further online updates a Q-function to shape the retrieval distribution, while Read is driven by the learned Q-function, thereby realising adaptive case selection. More details are provided in Appendix B.

Memory Storage. Following the CBR agent in Definition 3.2, the Write operation appends each historical case $\left( { { s _ { t } } , { a _ { t } } , { r _ { t } } } \right)$ to the case bank $M _ { t } .$ , after each time step t:

$$
\mathrm { W r i t e } \big ( s _ { t } , a _ { t } , r _ { t } , M _ { t } \big ) = M _ { t + 1 } = M _ { t } \cup \big \{ \big ( s _ { t } , a _ { t } , r _ { t } \big ) \big \} .\tag{12}
$$

In this process, the state $s _ { t }$ is encoded using a frozen text encoder, while the action $a _ { t }$ and reward $r _ { t }$ are preserved in their original forms, as only the state representation requires vectorisation for subsequent retrieval operations. This Write operation is continuously performed throughout the agent's execution allowing the case bank to grow into a comprehensive and transferable repository of experiences incrementally By accumulating both successes and failures, the memory not only enables retrospective analysis for informed avoidance of past mistakes but also provides successful trajectories that prospectively guide future planning.

Non-Parametric Memory Retrieval. A cornerstone of Memento is its dynamically evolving Case Bank, which underpins its continual learning capability. At each planning step, this non-parametric memory module receives the task instruction and then retrieves relevant cases, comprising a mixture of successful and failed cases. This CBR method mirrors human analogical learning, where previously encountered outcomes shape decision-making (Aamodt and Plaza, 1994). Specifically, we retrieve the K nearest past cases from the case bank by computing the semantic similarity between the current state and past states. This design follows the mainstream CBR paradigm, which assumes that similar problems should have similar solutions (Wiratunga et al., 2024, Guo et al., 2025), thereby allowing the agent to prioritise cases whose historical contexts are most aligned with the current task. Formally, the Read operator of the non-parametric memory is defined as:

$$
\operatorname { R e a d } _ { \mathrm { N P } } ( s _ { t } , M _ { t } ) = \operatorname { T o p K } _ { ( s _ { i } , a _ { i } , r _ { i } ) \in M _ { t } } \sin { \big ( } \operatorname { e n c } ( s _ { t } ) , \operatorname { e n c } ( s _ { i } ) { \big ) } ,\tag{13}
$$

where $s _ { t }$ and $M _ { t }$ denote the query and case bank at time step t, respectively. Here, enc(·) represents the pretrained textual encoder and sim(·) denotes the cosine similarity function.

Parametric Memory Retrieval. To empower the agent to selectively leverage high-utility cases to augment planning from past experiences, we design a differential memory mechanism in Memento via a parametric Q-function. When writing new cases to the case bank, the parametric method, in contrast to the nonparametric approach that merely appends the tuple as in Eq. (12), concurrently updates the Q-function online. Meanwhile, with CBR applied only for planning in Memento, the CBR planner can be simplified to a single-step setting instead of a multi-step M-MDP. This single-step setting collapses the TD target in Eq. (10) to the immediate reward, thereby simplifying the learning objective. Without bootstrapping, the updating reduces to a supervised learning paradigm, which avoids non-stationary targets. Therefore, we can train a parametric Q-function $Q ( s , c ; \theta )$ end-to-end, dispensing with the kernel-based estimation in Eq. (9). Accordingly, the single-step Q-learning loss can be formulated as:

$$
\begin{array} { r } { \mathcal { L } ( \boldsymbol { \theta } ) = \mathbb { E } _ { ( s , c , r ) } \left[ \left( Q ( s , c ; \boldsymbol { \theta } ) - r \right) ^ { 2 } \right] , } \end{array}\tag{14}
$$

where the tuple $\{ ( s , c , r ) \}$ is stored in the replay buffer B and Q is implemented as a neural network. Noting that the reward signal in deep research tasks is binary $( r \in \{ 0 , 1 \} )$ , we replace the Mean Squared Error (MSE) objective with a cross-entropy (CE) loss, since MSE loss suffers from vanishing gradients near 0/1, whereas CE loss provides more numerically stable signals. Thus, we reformulate the training objective as a binary classification loss:

$$
\mathcal { L } ( \theta ) = \mathbb { E } _ { ( s , c , r ) } \left[ - r \log Q ( s , c ; \theta ) - ( 1 - r ) \log \left( 1 - Q ( s , c ; \theta ) \right) \right] ,\tag{15}
$$

where Q can be seen as a normalised value representing the probability $p ( r = 1 | s , c ; \theta )$ , i.e., the likelihood that the retrieved case c is a good reference for the current state s given the case bank M. Unlike the non-parametric approach that only preserves new cases, the parametric memory also refines the Q-function during Write, enabling each update to both record a new case and update the overall Q-value landscape.

During retrieval, the learned Q-function is used to compute the retrieval policy distribution via Eq. (7), from which cases can be sampled. To reduce the randomness of case selection and enhance the interpretability of the agent's decision process, the Read operation of the parametric memory applies a TopK operator to select the K cases with the highest Q-values, which are used as planning references:

$$
\mathrm { R e a d } _ { \mathrm { p } } ( s _ { t } , M _ { t } ) = \mathrm { T o p K } Q ( s _ { t } , c _ { i } ; \theta ) .\tag{16}
$$

By continually updating the Q-function with new samples, the parametric memory module learns to capture the latent patterns between states and cases, thereby producing a closer approximation to the underlying distribution of the case retrieval policy $\mu ^ { * }$

## 4.3. Tool Usage

Besides the inherent requirement for long task execution sequences and multi-turn interactions, deep research tasks also place stringent demands on the atomic actions, which require the agent to be able to acquire external information and subsequently process, integrate, and analyse it. Thus, we design a suite of tools for Memento accessible via the MCP protocol, comprising modules for information retrieval such as search engines and web crawlers, as well as components for processing and analysing multimodal information, including video and image data, and files in various formats.

External Information Acquisition. To support open-ended tasks requiring access to up-to-date external knowledge (e.g., GAIA, BrowseComp), we design a search toolkit that integrates both retrieval and content results from multiple sources such as Google3, Bing 4, Duckduckgo ⁵, and Brave 6. Retrieved candidates are then re-ranked based on semantic similarity to the query context, ensuring relevance and precision. To supplement this, we incorporate Crawl4AIto fetch and parse the full web content of selected results when deeper understanding is required by the executor. In other words, the search tool functions as a coarse filter based on keyword matching in the user query, while the crawler serves as a fine-grained mechanism to extract detailed information from the retrieved sources when necessary.

Multimodal Heterogeneous Information Processing. To support downstream reasoning over heterogeneous data sources, we implemented a versatile and fine-grained document processing toolkit that automatically extracts information from a broad spectrum of file types and modalities. For example, images are captioned using a vision-language model (VLM); audio is transcribed via automated speech recognition; PowerPoint files are parsed slide-by-slide with embedded image descriptions; spreadsheets are converted to a readable row-wise layout; archives are unpacked; plain text and code files are read directly; JSON and XML are parsed into structured objects; Word documents are translated into Markdown; and videos receive natural-language summaries from VLMs. For PDFs or unsupported formats, a fallback extraction via Chunkr AI8 or plain-text parsing is used. This toolkit offers a unified interface for accessing and interpreting content across diverse file types and modalities, streamlining the handling of heterogeneous data in real-world scenarios.

Reasoning. The reasoning and analysis toolkit integrates code execution and mathematical computation to support robust, automated analysis within the Memento framework. The Code tool provides a sandboxed environment for writing, running, and managing code within a unified workspace. Users can create files, execute shell or Python commands, and inspect outputs – all within a persistent task directory. Python scripts are validated against a security whitelist to ensure safe execution, supporting commonly used libraries such as numpy, pandas, and torch. The workspace maintains state across steps, enabling iterative development. This agent is crucial for solving data analysis, automation, or dynamic code generation tasks. Complementing this, the Math tool handles fundamental arithmetic operations.

## 5. Experiments

In this paper, we investigate the Deep Research agent, which necessitates tool use and supports multiple rounds of interaction with external, real-world environments. To comprehensively evaluate the agent's capabilities, we select four datasets, each representing a distinct aspect of the research challenge: (i) long-horizon tool use and planning (GAIA) (Mialon et al., 2023), (ii) real-time web-based research (DeepResearcher) (Zheng et al., 2025), (iii) concise factual accuracy (SimpleQA) (Wei et al., 2024), and (iv) exploration at the frontier of human knowledge (HLE) (Phan et al., 2025).

<table><tr><td rowspan="2">Method</td><td colspan="2">NQ</td><td colspan="2">TQ</td><td colspan="2">HotpotQA</td><td colspan="2">2Wiki</td><td colspan="2">Musique</td><td colspan="2">Bamboogle</td><td colspan="2">PopQA</td><td colspan="2">Avg</td></tr><tr><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td></tr><tr><td>Prompt Based</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>CoT</td><td>19.8</td><td>32.0</td><td>45.6</td><td>48.2</td><td>24.4</td><td>27.9</td><td>26.4</td><td>27.3</td><td>8.5</td><td>7.4</td><td>22.1</td><td>21.6</td><td>17.0</td><td>15.0</td><td>23.6</td><td>26.1</td></tr><tr><td>CoT + RAG</td><td>42.0</td><td>59.6</td><td>68.9</td><td>75.8</td><td>37.1</td><td>43.8</td><td>24.4</td><td>24.8</td><td>10.0</td><td>10.0</td><td>25.4</td><td>27.2</td><td>46.9</td><td>48.8</td><td>37.7</td><td>43.2</td></tr><tr><td>Search-o1 (Web) (Li et al., 2025c)</td><td>32.4</td><td>55.1</td><td>58.9</td><td>69.5</td><td>33.0</td><td>42.4</td><td>30.9</td><td>37.7</td><td>14.7</td><td>19.7</td><td>46.6</td><td>53.6</td><td>38.3</td><td>43.4</td><td>35.2</td><td>45.0</td></tr><tr><td>Training Based</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Search-r1-base (Jin et al., 2025)</td><td>45.4</td><td>60.0</td><td>71.9</td><td>76.2</td><td>55.9</td><td>63.0</td><td>44.6</td><td>47.9</td><td>26.7</td><td>27.5</td><td>56.5</td><td>57.6</td><td>43.2</td><td>47.0</td><td>48.3</td><td>53.8</td></tr><tr><td>Search-r1-instruct (Jin et al., 2025)</td><td>33.1</td><td>49.6</td><td>44.7</td><td>49.2</td><td>45.7</td><td>52.5</td><td>43.4</td><td>48.8</td><td>26.5</td><td>28.3</td><td>45.0</td><td>47.2</td><td>43.0</td><td>44.5</td><td>39.6</td><td>45.6</td></tr><tr><td>R1-Searcher (Song et al., 2025)</td><td>35.4</td><td>52.3</td><td>73.1</td><td>79.1</td><td>44.8</td><td>53.1</td><td>59.4</td><td>65.8</td><td>22.8</td><td>25.6</td><td>64.8</td><td>65.6</td><td>42.7</td><td>43.4</td><td>47.1</td><td>53.7</td></tr><tr><td>DeepResearcher (Zheng et al., 2025)</td><td>39.6</td><td>61.9</td><td>78.4</td><td>85.0</td><td>52.8</td><td>64.3</td><td>59.7</td><td>66.6</td><td>27.1</td><td>29.3</td><td>71.0</td><td>72.8</td><td>48.5</td><td>52.7</td><td>51.8</td><td>60.5</td></tr><tr><td>Ours</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Memento (GPT-4.1 + o4-mini)</td><td>42.0</td><td>74.6</td><td>85.5</td><td>93.9</td><td>66.5</td><td>81.6</td><td>81.4</td><td>94.1</td><td>40.6</td><td>53.3</td><td>86.2</td><td>92.8</td><td>64.0</td><td>72.5</td><td>66.6</td><td>80.4</td></tr></table>

Table 1: Performance comparison of prompt-based, training-based, and our approach on seven open-domain QA datasets. We report the F1 score and PM scores. The last two columns give the weighted average (Avg) across all benchmarks, where Bamboogle contributes 125 examples and every other dataset 512 examples. The results of prompt-based and training-based methods using Qwen2.5 (7B) are referred to DeepResearcher (Zheng et al., 2025).

## 5.1. Datasets

To evaluate the general-purpose reasoning capabilities of Memento, we adopt the GAIA benchmark (Mialon et al., 2023), which comprises 450 non-trivial questions with unambiguous answers – 300 in the test set and 150 in the validation set. Each question requires varying levels of tool use and autonomous planning, and the dataset is stratified into three difficulty levels: Level 1: Requires approximately 5 steps using a single tool; Level 2: Requires 5–10 steps involving multiple tools; Level 3: Involves up to 50 steps with no restrictions on the number or type of tools. Each level includes a public validation split and a private test split with hidden ground-truth answers and metadata.

We further evaluate Memento on broader benchmarks compiled in DeepResearcher (Zheng et al., 2025), which draws from seven open-domain QA datasets: Natural Questions (NQ) (Kwiatkowski et al., 2019), TriviaQA (TQ) (Joshi et al., 2017), HotpotQA (Yang et al., 2018), 2Wiki (Ho et al., 2020), MusiQue (Trivedi et al., 2022), Bamboogle (Press et al., 2022), and PopQA (Mallen et al., 2022). Each dataset contributes 512 examples, except Bamboogle, which provides 125 high-quality samples curated to minimise contamination and emphasise web-based synthesis.

Additionally, we include two challenging benchmarks: 1) SimpleQA (Wei et al., 2024), consisting of 4,330 fact-seeking questions, focuses on factual accuracy. 2) Humanity's Last Exam (HLE) (Phan et al., 2025) with 2,500 questions across diverse academic subjects, assesses the limits of broad-domain reasoning.

## 5.2. Evaluation Metrics

As each GAIA query has a single reference answer, we follow the GAIA leaderboard and use the Exact Match (EM) metric, which marks a prediction as correct only if it exactly matches the ground-truth answer after standard normalisation (lowercasing, punctuation and article removal, whitespace normalisation). The EM score reflects the percentage of perfectly matched answers.

However, EM cannot accurately reflect the capabilities of an LLM agent, as it overlooks the diversity of expression. We use the macro-F1 score to evaluate the DeepResearcher, SimpleQA, and HLE datasets.

<table><tr><td>Agent name</td><td>Model family</td><td>Average score (%)</td><td>Level 1 (%)</td><td>Level 2 (%)</td><td>Level 3 (%)</td></tr><tr><td colspan="6">Valiadation Dataset</td></tr><tr><td>Memento (Pass@3)</td><td>GPT4.1, 03</td><td>87.88</td><td>96.23</td><td>90.70</td><td>61.54</td></tr><tr><td>Alita</td><td>Claude 4 Sonnet, GPT-40</td><td>87.27</td><td>88.68</td><td>89.53</td><td>76.92</td></tr><tr><td>Skywork Super Agents v1.1</td><td>skywork-agent, Claude 3.7 Sonnet, Whisper</td><td>82.42</td><td>92.45</td><td>83.72</td><td>57.69</td></tr><tr><td>Langfun Agent</td><td>Gemini 2.5 Pro</td><td>79.39</td><td>88.68</td><td>80.23</td><td>57.69</td></tr><tr><td>AWorld</td><td>GPT-4o, DeepSeek-V3, Claude 4, Gemini 2.5 Pro</td><td>77.58</td><td>88.68</td><td>77.91</td><td>53.85</td></tr><tr><td>Manus</td><td></td><td>73.30</td><td>86.50</td><td>70.10</td><td>57.70</td></tr><tr><td>OWL-Workforce</td><td>Claude 3.7 Sonnet</td><td>69.09</td><td>84.91</td><td>67.44</td><td>42.31</td></tr><tr><td>OpenAI DeepResearch</td><td>03</td><td>67.40</td><td>74.30</td><td>69.10</td><td>47.60</td></tr><tr><td>OWL-Roleplaying</td><td>GPT-4o and o3-mini</td><td>58.18</td><td>81.13</td><td>54.65</td><td>23.08</td></tr><tr><td>Open Deep Research</td><td>01</td><td>55.15</td><td>67.92</td><td>53.49</td><td>34.62</td></tr><tr><td colspan="6">Test Dataset</td></tr><tr><td>Su Zero Ultra</td><td></td><td>80.40</td><td>93.55</td><td>77.36</td><td>65.31</td></tr><tr><td>h2oGPTe Agent v1.6.33</td><td>Claude 3.7 Sonnet, Gemini 2.5 Pro</td><td>79.73</td><td>89.25</td><td>79.87</td><td>61.22</td></tr><tr><td>Memento</td><td>GPT4.1, 03</td><td>79.40</td><td>90.32</td><td>75.47</td><td>71.43</td></tr><tr><td>h2oGPTe Agent v1.6.32</td><td>Claude 3.7 Sonnet, Gemini 2.5 Pro</td><td>79.07</td><td>90.32</td><td>77.99</td><td>61.22</td></tr><tr><td>Aworld</td><td>GPT-4o, DeepSeek-V3, Claude 4 sonnet, Gemini 2.5 Pro</td><td>77.08</td><td>93.55</td><td>76.73</td><td>46.94</td></tr></table>

Table 2: Top results on the GAIA Leaderboard as of June 26, 2025, Memento achieves the Top-1 performance on the validation set and the test set in open-source agent frameworks.

Meanwhile, Partial Match (PM) indicates the partial semantic match scores between LLMs' generated answers and gold answers. We utilise GPT-4o-mini as the answer evaluator to give the scores and the prompt the same as DeepResearcher (Zheng et al., 2025).

## 5.3. Model Configurations

The Planner is powered by GPT-4.1, the Executor by o3 for GAIA and o4-mini for other datasets, the image processing by GPT-4o, the video agent by Gemini 2.5 Pro and the audio agent by Assembly AI. For the non-parametric CBR, we encode sentences with SimCSE and rank candidate cases using cosine similarity. For the parametric CBR, we initialise sentence representations with SimCSE and implement the Q-function as a two-layer MLP to assign the Q value. Meanwhile, the CBR planner's state at each step often contains information inherited from previous states. To avoid redundant storage, only the state, action, and reward from the final step of each trajectory are written to memory, ensuring that the case bank remains both compact and informative.

The Offline Executor setting refers to one static executor, removing the planner, case memory, and all external tools, so it reflects only raw parametric knowledge from LLMs. The Online Executor starts from that stripped-down baseline but reconnects the same executor to live search and other MCP tools, reflecting the value of real-time retrieval and tool execution. Memento (w/o CBR) keeps episodic memory disabled, allowing us to measure the extra gain delivered specifically by case-based reasoning.

## 5.4. Experimental Results

Deep Researcher. We include this dataset to test real-time web research, evidence retrieval, cross-page synthesis, and multi-hop reasoning. As shown in Table 1, Memento augmented with MCP tools (e.g., search engine, browser) reaches an average 66.6% F1 across the seven DeepResearcher benchmarks, nearly doubling the 37.7% F1 of the CoT + RAG baseline. This demonstrates that real-time, online retrieval tools can rival or

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/a048ab4be4ced83b5eecf2060641e0a65ba79e8b4f7891ed0e347e7b7df8f862.jpg)

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/4ec74586784829de4e2d41c3492a4dbe443d56a2846688f57c01568a77a8ba87.jpg)  
Figure 4: Performance on SimpleQA and HLE. The SimpleQA results are from WebSailor (Li et al., 2025b), and the HLE results are from the official website.

even exceed carefully curated static databases.

GAIA (Validation & Test). To assess robustness in long-horizon planning, tool orchestration, and execution, we employ the GAIA benchmark. Memento attains the top-1 ranking on the validation set and 4th place on the test set, outperforming most existing agent frameworks (Table 2). Notably, it surpasses widely used open-source frameworks, including Manus (Liang et al., 2025), Aworld (Alibaba, 2025), and OWL (Camel-AI, 2025), on both validation and test sets.

For the GAIA validation evaluation, we initialise memory from scratch and iteratively store both successful and failed trajectories in the case bank over three iterations. Using GPT-4.1 as the planner and o3 as the executor, Memento achieves 87.88% accuracy on the validation set. For the GAIA test set, performance is based solely on the case bank accumulated during validation, yielding an accuracy of 79.40%. Although Memento demonstrates strong overall performance, challenges remain for Level 3 tasks that require extended reasoning horizons and advanced tool coordination.

Humanity's Last Exam (HLE). To evaluate the frontier of human knowledge and the complex reasoning ability in long-tail, specialised domains, we include the HLE. Using our planner executor architecture, with planner GPT-4.1 and executor o4-mini with tools, Memento attains 24.4% PM, ranking second overall and within 0.92 points of GPT-5 at 25.32%, while outperforming Gemini-2.5-Pro at 21.64%, o3-high at 20.32%, and o4-mini-high at 18.08%. These results demonstrate that continual learning through CBR effectively transforms episodic experiences into reusable knowledge, offering a complementary pathway to generalisation even in long-tail domains where conventional tool usage and retrieval methods struggle.

SimpleQA. To evaluate Memento's reliability and robustness against hallucination in single-hop factual question answering, we employ the SimpleQA benchmark. As illustrated in Figure 4, Memento, implemented with a planner-executor framework (GPT-4.1 as the planner and o4-mini as the executor) augmented with tool use, achieves the highest accuracy among all baselines. Specifically, it reaches an accuracy of

<table><tr><td rowspan="2">Dataset</td><td colspan="2">K=0</td><td colspan="2">K=1</td><td colspan="2">K=2</td><td colspan="2">K=4</td><td colspan="2">K=8</td><td colspan="2">K=16</td><td colspan="2">K=32</td></tr><tr><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td><td>F1</td><td>PM</td></tr><tr><td>NQ (Kwiatkowski et al., 2019)</td><td>39.5</td><td>67.8</td><td>41.1</td><td>74.4</td><td>41.3</td><td>72.7</td><td>41.9</td><td>73.0</td><td>41.7</td><td>73.8</td><td>42.1</td><td>73.2</td><td>42.2</td><td>75.4</td></tr><tr><td>TQ (Joshi et al., 2017)</td><td>81.1</td><td>89.1</td><td>86.1</td><td>93.8</td><td>86.2</td><td>93.9</td><td>86.3</td><td>94.1</td><td>85.8</td><td>94.1</td><td>85.9</td><td>94.3</td><td>85.5</td><td>93.9</td></tr><tr><td>HotpotQA (Yang et al., 2018)</td><td>62.0</td><td>76.0</td><td>65.4</td><td>80.7</td><td>65.7</td><td>81.3</td><td>67.4</td><td>84.2</td><td>66.6</td><td>82.0</td><td>65.5</td><td>82.0</td><td>66.4</td><td>83.2</td></tr><tr><td>2Wiki (Ho et al., 2020)</td><td>78.3</td><td>90.0</td><td>81.3</td><td>94.9</td><td>80.9</td><td>94.1</td><td>81.0</td><td>94.7</td><td>82.0</td><td>94.5</td><td>81.1</td><td>93.6</td><td>81.0</td><td>94.1</td></tr><tr><td>Musique (Trivedi et al., 2022)</td><td>35.6</td><td>43.8</td><td>39.8</td><td>50.2</td><td>40.1</td><td>52.1</td><td>41.6</td><td>51.0</td><td>41.0</td><td>52.1</td><td>39.6</td><td>51.4</td><td>40.3</td><td>50.4</td></tr><tr><td>Bamboogle (Press et al., 2022)</td><td>77.5</td><td>83.2</td><td>85.9</td><td>91.2</td><td>84.1</td><td>91.2</td><td>84.7</td><td>90.4</td><td>84.9</td><td>91.2</td><td>85.2</td><td>92.0</td><td>83.0</td><td>87.2</td></tr><tr><td>PopQA (Mallen et al., 2022)</td><td>57.9</td><td>63.9</td><td>62.6</td><td>70.1</td><td>63.4</td><td>71.3</td><td>63.6</td><td>70.9</td><td>62.7</td><td>69.2</td><td>64.1</td><td>70.9</td><td>63.2</td><td>69.4</td></tr><tr><td>Average</td><td>59.9</td><td>72.2</td><td>63.6</td><td>77.9</td><td>63.7</td><td>78.1</td><td>64.5</td><td>78.5</td><td>64.1</td><td>78.2</td><td>63.9</td><td>78.1</td><td>63.9</td><td>78.1</td></tr></table>

Table 3: The performance of Memento on the DeepResearcher dataset across different numbers of cases. We use gpt-4.1 as the planner and o4-mini as the executor.
<table><tr><td>Method</td><td>Iter 1</td><td>Iter 2</td><td>Iter 3</td><td>Iter 4</td><td>Iter 5</td></tr><tr><td colspan="6">Baseline</td></tr><tr><td>Memento w/o CBR</td><td>78.65</td><td>80.93</td><td>82.62</td><td>83.53</td><td>84.47</td></tr><tr><td colspan="6">Case-based Continual Learning</td></tr><tr><td>Memento w/ Non-Parametric CBR</td><td>79.84</td><td>81.87</td><td>83.09</td><td>84.03</td><td>84.85</td></tr><tr><td>Memento w/ Parametric CBR</td><td>80.46</td><td>82.84</td><td>84.10</td><td>84.85</td><td>85.44</td></tr></table>

Table 4: Performance improvement of Memento over five learning iterations on the DeepResearcher dataset, demonstrating the benefit of accumulating cases in the Case Bank.

95.0%, outperforming WebSailor (93.5%), WebDancer (90.5%), WebThinker (77.5%), and DeepSeek-r1- React (72.2%). These results demonstrate that Memento provides strong factual reliability and substantially mitigates hallucination on straightforward single-hop queries, establishing a new state-of-the-art over prior web-agent baselines.

## 5.5. Ablation Studies

We analyse Memento's hyper-parameter selection, component-wise Analysis, learning curves for both parametric and non-parametric case-based reasoning, out-of-distribution performance, and token costs.

## 5.5.1. Hyper-parameter Selection

Increasing the number of retrieved cases in CBR raises computational cost and can introduce noise from irrelevant examples. To evaluate this, we vary K in 0, 2, 4, 8, 16, 32 on the DeepResearcher dataset. As shown in Table 3, performance improves up to K = 4 – yielding the highest F1 (64.5) and PM (78.5) – but plateaus or slightly declines for larger K. This suggests that CBR benefits from a small, high-quality memory, unlike few-shot prompting, where more examples often help (Agarwal et al., 2024). Careful case selection and memory curation are thus crucial for continual learning.

## 5.5.2. Component-wise Analysis

From Table 5, we observe a consistent pattern across HLE, SimpleQA, and DeepResearcher. Moving from an offline executor to live tools generally reduces hallucination and increases both F1 and PM, though the

<table><tr><td>Model</td><td>Humanities/SC</td><td>Math</td><td>Chemistry</td><td></td><td>Other</td><td>Physics</td><td>Engineering</td><td>Biology/Medicine</td><td>CS/AI</td><td>Avg</td></tr><tr><td>Offline Executor</td><td>5.2/9.6</td><td>7.1/5.8</td><td>2.3/7.9</td><td>2.9/11.4</td><td>7.6/4.6</td><td>12.8/14.0</td><td></td><td>5.2/17.7</td><td>6.5/11.9</td><td>6.4/8.7</td></tr><tr><td>Online Executor</td><td>10.8/24.9</td><td>13.1/16.0</td><td>6.9/9.3</td><td>14.0/16.3</td><td>7.8/10.2</td><td>7.5/5.3</td><td></td><td>5.7/17.2</td><td>13.3/15.4</td><td>11.2/15.8</td></tr><tr><td>Memento w/o CBR</td><td>25.5/29.2</td><td>24.9/16.3</td><td>17.4/21.1</td><td>24.8/24.1</td><td>18.4/10.8</td><td>15.8/8.8</td><td></td><td>10.0/18.7</td><td>25.4/12.4</td><td>22.2/17.4</td></tr><tr><td>Memento</td><td>28.4/33.0</td><td>30.9/24.2</td><td>18.7/22.7</td><td>28.5/32.4</td><td>22.9/19.1</td><td>15.9/12.1</td><td></td><td>14.0/26.1</td><td>28.5/18.5</td><td>26.7/24.4</td></tr><tr><td colspan="9">(a) HLE</td></tr><tr><td>Model</td><td>Art</td><td>Geography</td><td>Science &amp; Tech</td><td>Politics</td><td>Sports Other</td><td>TV Shows</td><td>Music</td><td>History</td><td>Video Games</td><td>Avg</td></tr><tr><td>Offline Executor</td><td>16.5/19.6 25.7/31.1</td><td></td><td>20.1/24.7</td><td>25.8/24.8</td><td>18.8/19.0 15.8/14.9</td><td>12.6/13.3</td><td>15.7/17.6</td><td>25.9/26.6</td><td>15.5/13.3</td><td>19.7/21.5</td></tr><tr><td>Online Executor</td><td>49.7/82.9</td><td>45.1/82.5</td><td>59.4/87.7</td><td>51.6/86.9</td><td>46.6/90.1</td><td>48.7/86.4 39.5/84.3</td><td>43.1/88.5</td><td>49.7/83.8</td><td>34.7/78.6</td><td>48.5/84.8</td></tr><tr><td>Memento w/o CBR Memento</td><td>83.8/92.2</td><td>71.8/84.9</td><td>87.1/94.1</td><td>83.7/90.8</td><td>77.4/86.4</td><td>81.2/90.7 70.0/81.6</td><td>80.7/89.1</td><td>79.1/86.1</td><td>81.2/88.9</td><td>81.0/89.7</td></tr><tr><td></td><td>86.9/96.4</td><td>76.6/91.7</td><td>89.3/96.9</td><td>87.1/95.6</td><td>82.2/93.5</td><td>84.2/95.4 77.3/90.8</td><td>83.3/95.0</td><td>85.7/94.8</td><td>86.3/95.6</td><td>84.7/95.0</td></tr><tr><td colspan="9">(b) SimpleQA</td></tr><tr><td>Method</td><td>NQ</td><td></td><td>TQ</td><td>HotpotQA</td><td>2Wiki</td><td>Musique</td><td>Bamboogle</td><td>PopQA</td><td></td><td>Avg</td></tr><tr><td>Offline Executor</td><td>39.7/70.1</td><td></td><td>75.8/89.1</td><td>50.7/67.2</td><td>44.8/56.0</td><td>26.9/35.7</td><td>76.0/84.0</td><td></td><td>48.0/53.5</td><td>48.8/62.8</td></tr><tr><td>Online Executor</td><td>23.3/55.3</td><td></td><td>41.9/80.7</td><td>34.4/67.8</td><td>33.6/66.2</td><td>23.0/39.7</td><td>45.8/77.6</td><td></td><td>24.9/50.2</td><td>30.8/60.7</td></tr><tr><td>Memento w/o CBR</td><td>39.5/67.8</td><td></td><td>81.8/89.1</td><td>62.0/76.0</td><td>78.3/90.0</td><td>35.6/43.8</td><td></td><td>77.5/83.2</td><td>57.9/63.9</td><td>59.9/72.2</td></tr><tr><td>Memento</td><td>42.0/74.6</td><td></td><td>85.5/93.9</td><td>66.5/81.6</td><td>81.4/94.1</td><td>40.6/53.3</td><td></td><td>86.2/92.8</td><td>64.0/72.5</td><td>66.6/80.4</td></tr></table>

(c) DeepResearcher

Table 5: Ablation results across three benchmarks. Each cell shows F1/PM. We use gpt-4.1 as the planner and o4-mini as the executor.

magnitude depends on task type (SimpleQA: +28.8 F1 / +63.3 PM, HLE: +4.8 / +7.1), and may even hurt on open-domain data (DeepResearcher: -18.0 / -2.1). Introducing planning (Memento w/o CBR) yields robust gains on each benchmark (HLE: +11.0 / +1.6, SimpleQA: +32.5 / +4.9, DeepResearcher: +29.1 / +11.5), indicating that explicit decomposition and tool orchestration systematically improve execution. Finally, case-based reasoning provides consistent, additive improvements (HLE: +4.5 / +7.0, SimpleQA: +3.7 / +5.3, DeepResearcher: +6.7 / +8.2). For HLE, however, without sufficient domain knowledge encoded in the backbone model, neither tool usage nor planning alone can reliably produce correct answers on long-tail, expert-level tasks. For DeepResearcher, we also identify data contamination (Shumailov et al., 2024) across the seven evaluated benchmarks, evidenced by a noticeable drop in both F1 and PM when moving from the offline executor to the online executor without planning (DeepResearcher: -18.0 F1 / -2.1 PM). This aligns with broader findings in the field (Sun et al., 2022, Yu et al., 2022, Zhou et al., 2025): simply using external knowledge can sometimes negatively affect the model, while the internal knowledge within the model plays an important role in QA tasks and can even outperform RAG.

## 5.5.3. Continual Learning Ability Boosted by Parametric and Non-Parametric CBR

Figure 1c and Table 4 present the continual learning curves across different memory designs for the Memento framework, comparing the performance of three configurations: Memento with non-parametric CBR or parametric CBR and Memento without CBR. The results demonstrate that the full Memento architecture consistently outperforms the ablated versions across all iterations, achieving higher accuracy at each step. Notably, removing CBR leads to a noticeable decline in performance, highlighting the effectiveness and complementary benefits of both parametric CBR and non-parametric CBR components in enhancing the continual learning capability of Memento. More importantly, we observe a learning curve of the accuracy on the DeepResearcher dataset with increased iterations, suggesting that memory-based approaches can effectively enhance LLM agents without requiring parameter updates.

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/cb151d6152fae5a5565d2f5de2133bc2d283bab4aa898847a29bcbe8663061a1.jpg)

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/7fa6afe9aef19ce5237b10783af6dafb3cec8b70053dd8b2e82d3c7a12cf1b6c.jpg)

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/f41e10541fa14fa492b51730648e24f0e54433d0b6941daa60f46a123952057a.jpg)  
Figure 5: The average number of each task type per level, highlighting the dominance of code, search, and crawl tasks as difficulty level increases.

Although we attempted to locate any performance drops along the learning curve, in practice, such inflexion points are elusive. With only about 3k training data, the Case Bank saturates quickly. Each additional iteration, therefore, contains progressively fewer previously unseen (and thus potentially failing) cases. In our simulated, open-ended, but ultimately finite environment, we observe rapid convergence with only marginal gains after a few iterations. Consequently, adding many more iterations yields diminishing returns and contributes little to our understanding of memory-based continual learning.

## 5.5.4. Generalisation across Tasks

To assess out-of-distribution (OOD) generalisation, we follow the evaluation protocol of Zheng et al. (2025). Specifically, MusiQue (Trivedi et al., 2022), Bamboogle (Press et al., 2022), and PopQA (Mallen et al., 2022) are selected as OOD datasets due to their distinct question styles and information distributions, while NQ (Kwiatkowski et al., 2019), TQ (Joshi et al., 2017), HotpotQA (Yang et al., 2018), and 2Wiki (Ho et al., 2020) are used for training. We first collect and store trajectories from the training datasets in the case bank. During inference, Memento retrieves the four most relevant cases from the case bank for each target query. As shown in Figure 1d, Memento achieves substantial improvements on all OOD benchmarks, with absolute gains ranging from 4.7% to 9.6%. These results highlight the effectiveness of case-based reasoning in enhancing generalisation to unseen tasks.

## 6. Discussion and Analysis

Building on the results in § 5 that establish the effectiveness of Memento, we further analyse its efficiency and operational behaviour. Specifically, we (i) analyse the average number of tool calls per task across three difficulty levels to assess how the MCP framework adapts as task complexity increases, (ii) characterise tool-call statistics, and (iii) evaluate the impact of using reasoning-oriented versus general-purpose models

<table><tr><td>Planner</td><td>Executor</td><td>Level 1</td><td>Level 2</td><td>Level 3</td><td>Average</td></tr><tr><td>gpt-4.1</td><td>03</td><td>77.36%</td><td>69.77%</td><td>61.54%</td><td>70.91%</td></tr><tr><td>03</td><td>03</td><td>73.58%</td><td>63.95%</td><td>38.46%</td><td>63.03%</td></tr><tr><td>Qwen3-32B-Fast</td><td>o4-mini</td><td>62.26%</td><td>56.98%</td><td>26.92%</td><td>53.94%</td></tr><tr><td>Qwen3-32B-Slow</td><td>04-mini</td><td>56.60%</td><td>36.05%</td><td>23.08%</td><td>40.61%</td></tr></table>

Table 6: The impact of fast and slow think mode on GAIA validation dataset (pass@1).

## 6.1. The Number of Tokens per Task

As shown in Figure 5, code, search, and crawl tasks dominate across all levels, with their usage increasing notably as difficulty rises. Importantly, while overall tool usage grows with task complexity, the most challenging problems increasingly rely on the model's internal reasoning to interpret and aggregate evidence from prior tool outputs, rather than simply calling more tools via MCP. This highlights the importance of effective integration between planning, memory, and evidence aggregation for solving open-ended, long-horizon deep research tasks.

## 6.2. Statistics of MCP Tools

As shown in Figure 6, we randomly sample 10 tasks from the GAIA validation, respectively, to calculate the tokens and costs per task. Average response tokens rise sharply with task difficulty: Level 1 queries required 26k input tokens and 4.7k output tokens, Level 2 grew to 48k/6.9k, and Level 3 peaked at 121k/9.8k. This highlights that the primary computational burden in complex scenarios stems from integrating and analysing multi-step tool outputs, rather than from generating long responses.

We observe that the output tokens remain stable across task levels, as the final answers typically require only short responses. This demonstrates that our system effectively controls generation length and avoids unnecessary verbosity during inference. However, due to the

![](D:/VSCODE/mineru_ocr/mineru_out/12345/ocr/images/7d0d1528b664c3bab9948be19cd664f2c2e43f8ba29a2d1538819e81a3bb061c.jpg)  
Figure 6: Token costs on the GAIA.

complexity and unpredictability of real-world environments, the input context grows significantly with task difficulty. As tasks become more complex, more detailed observations, plans, tool outputs, and intermediate reasoning steps must be incorporated into the input prompts, resulting in a substantial increase in the number of input tokens.

## 6.3. The Impact of Fast and Slow Think Mode

Table 6 compares the impact of fast- and slow-thinking planners on overall system performance (pass@1) across different task difficulties. The results show that pairing the fast, non-deliberative GPT-4.1 planner with the o3 executor yields the highest average accuracy (70.9%), outperforming the more deliberative o3 planner (63.03%) even when both use the same executor. Similarly, when using the o4-mini executor, GPT-4.1 achieves a substantial 16.4% improvement over o3. The Qwen3-32B models further confirm this trend, with the fast planner consistently outperforming its slow counterpart.

Analysis of system traces reveals several key reasons for the fast planner's superiority. The planner relying on the o3 model often either answers directly – skipping plan generation altogether – or produces overly verbose plans, which can mislead the executor with incomplete instructions. Additionally, in complex multi-step reasoning fields, the slow planner tends to compress solutions into a single, convoluted chain of thought, while the fast planner effectively decomposes problems into manageable sub-tasks.

Overall, these findings highlight that in modular LLM systems, concise and structured planning leads to more effective downstream execution. Overly deliberative planning not only introduces unnecessary context and redundancy but also induces role confusion, thereby undermining the very specialisation that the two-stage architecture is designed to exploit.

## 7. Conclusion

We introduce Memento, a memory-based learning paradigm that enables LLM agents to adapt online search without updating model weights. Memento formalises deep research agents as a memory-based Markov Decision Process (MDP) and implements it within a planner-executor framework, leveraging an episodic case bank to record and retrieve trajectories for continual policy improvement. Empirically, we achieve strong performance across GAIA, DeepResearcher, and SimpleQA. Ablation studies reveal that both parametric and non-parametric CBR are critical to the significant performance gains, and that a small, curated memory yields optimal results. These findings motivate future work on deep research tasks using memory-based MDP.

## References

Agnar Aamodt and Enric Plaza. Case-based reasoning: Foundational issues, methodological variations, and system approaches. AI communications, 7(1):39–59, 1994.

Rishabh Agarwal, Avi Singh, Lei Zhang, Bernd Bohnet, Luis Rosias, Stephanie Chan, Biao Zhang, Ankesh Anand, Zaheer Abbas, Azade Nova, et al. Many-shot in-context learning. Advances in Neural Information Processing Systems, 37:76930–76966, 2024.

Alibaba. Aworld: A unified agent playground for computer and phone use tasks, 2025. URL https: //github.com/inclusionAI/AWorld.

John R Anderson. The architecture of cognition. Psychology Press, 2013.

John R Anderson, Michael Matessa, and Christian Lebiere. Act-r: A theory of higher level cognition and its relation to visual attention. Human-Computer Interaction, 12(4):439–462, 1997.

Kevin D Ashley. Case-based reasoning and its implications for legal expert systems. Artificial Intelligence and Law, 1(2):113–208, 1992.

Alan David Baddeley. Working memory. Philosophical Transactions of the Royal Society of London. B, Biological Sciences, 302(1110):311–324, 1983.

ByteDance. Deerflow: Deep exploration and efficient research framework. https://deerflow. tech/z, 2025.

Camel-AI. Owl: Optimized workforce learning for general multi-agent assistance in real-world task automation,2025. URL https://github.com/camel-ai/owl.

Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, and Deshraj Yadav. Mem0: Building productionready ai agents with scalable long-term memory. arXiv preprint arXiv:2504.19413, 2025.

Gautam Choudhary, Natwar Modani, and Nitish Maurya. React: A review comment dataset for actionability (and more). In Web Information Systems Engineering-WISE 2021: 22nd International Conference on Web Information Systems Engineering, WISE 2021, Melbourne, VIC, Australia, October 26–29, 2021, Proceedings, Part II 22, pages 336–343. Springer, 2021.

Filippos Christianos, Georgios Papoudakis, Matthieu Zimmer, Thomas Coste, Zhihao Wu, Jingxuan Chen, Khyati Khandelwal, James Doran, Xidong Feng, Jiacheng Liu, et al. Pangu-agent: A fine-tunable generalist agent with structured reasoning. arXiv preprint arXiv:2312.14878, 2023.

Can Cui, Wei Wang, Meihui Zhang, Gang Chen, Zhaojing Luo, and Beng Chin Ooi. Alphaevolve: A learning framework to discover novel alphas in quantitative investment. In Proceedings of the 2021 International conference on management of data, pages 2208–2216, 2021.

Lutfi Eren Erdogan, Nicholas Lee, Sehoon Kim, Suhong Moon, Hiroki Furuta, Gopala Anumanchipalli, Kurt Keutzer, and Amir Gholami. Plan-and-act: Improving planning of agents for long-horizon tasks. arXiv preprint arXiv:2503.09572, 2025.

Jiazhan Feng, Shijue Huang, Xingwei Qu, Ge Zhang, Yujia Qin, Baoquan Zhong, Chengquan Jiang, Jinxin Chi, and Wanjun Zhong. Retool: Reinforcement learning for strategic tool use in llms. arXiv preprint arXiv:2504.11536, 2025.

Zafeirios Fountas, Martin A Benfeghoul, Adnan Oomerjee, Fenia Christopoulou, Gerasimos Lampouras, Haitham Bou-Ammar, and Jun Wang. Human-like episodic memory for infinite context llms. arXiv preprint arXiv:2407.09450, 2024.

Anthony G Francis and Ashwin Ram. The utility problem in case-based reasoning. In Case-Based Reasoning: Papers from the 1993 Workshop, pages 160–161, 1993.

Yao Fu, Dong-Ki Kim, Jaekyeom Kim, Sungryull Sohn, Lajanugen Logeswaran, Kyunghoon Bae, and Honglak Lee. Autoguide: Automated generation and selection of state-aware guidelines for large language model agents. CoRR, 2024.

Yunfan Gao, Yun Xiong, Xinyu Gao, Kangxiang Jia, Jinliu Pan, Yuxi Bi, Yixin Dai, Jiawei Sun, Haofen Wang, and Haofen Wang. Retrieval-augmented generation for large language models: A survey. arXiv preprint arXiv:2312.10997, 2(1), 2023.

Paul W Glimcher. Understanding dopamine and reinforcement learning: the dopamine reward prediction error hypothesis. Proceedings of the National Academy of Sciences, 108(supplement\_3):15647–15654, 2011.

Google. Gemini deep research — your personal research assistant. https: //gemini.google/overview/ deep-research/?hl=en-GB, 2025.

Antoine Grosnit, Alexandre Maraval, James Doran, Giuseppe Paolo, Albert Thomas, Refinath Shahul Hameed Nabeezath Beevi, Jonas Gonzalez, Khyati Khandelwal, Ignacio Iacobacci, Abdelhakim Benechehab, et al. Large language models orchestrating structured reasoning achieve kaggle grandmaster level. arXiv preprint arXiv:2411.03562, 2024.

Siyuan Guo, Cheng Deng, Ying Wen, Hechang Chen, Yi Chang, and Jun Wang. Ds-agent: Automated data science by empowering large language models with case-based reasoning. In International Conference on Machine Learning (ICML), pages 16813–16848. PMLR, 2024.

Siyuan Guo, Huiwu Liu, Xiaolong Chen, Yuming Xie, Liang Zhang, Tao Han, Hechang Chen, Yi Chang, and Jun Wang. Optimizing case-based reasoning system for functional test script generation with large language models. In Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pages 4487–4498, 2025.

Tuomas Haarnoja, Haoran Tang, Pieter Abbeel, and Sergey Levine. Reinforcement learning with deep energy-based policies. In International conference on machine learning, pages 1352–1361. PMLR, 2017.

Tuomas Haarnoja, Aurick Zhou, Kristian Hartikainen, George Tucker, Sehoon Ha, Jie Tan, Vikash Kumar, Henry Zhu, Abhishek Gupta, Pieter Abbeel, et al. Soft actor-critic algorithms and applications. arXiv preprint arXiv:1812.05905, 2018.

Kostas Hatalis, Despina Christou, and Vyshnavi Kondapalli. Review of case-based reasoning for llm agents: theoretical foundations, architectural components, and cognitive integration. arXiv preprint arXiv:2504.06943, 2025.

Xanh Ho, Anh-Khoa Duong Nguyen, Saku Sugawara, and Akiko Aizawa. Constructing a multi-hop qa dataset for comprehensive evaluation of reasoning steps. arXiv preprint arXiv:2011.01060, 2020.

Yuxuan Huang, Yihang Chen, Haozheng Zhang, Kang Li, Meng Fang, Linyi Yang, Xiaoguang Li, Lifeng Shang, Songcen Xu, Jianye Hao, Shao Kun, and Jun Wang. Deep research agents: A systematic examination and roadmap. arXiv preprint arXiv:2506.18096, 2025.

Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon, Sercan Arik, Dong Wang, Hamed Zamani, and Jiawei Han. Search-r1: Training llms to reason and leverage search engines with reinforcement learning. arXiv preprint arXiv:2503.09516, 2025.

Mandar Joshi, Eunsol Choi, Daniel S Weld, and Luke Zettlemoyer. Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension. arXiv preprint arXiv:1705.03551, 2017.

Savya Khosla, Zhen Zhu, and Yifei He. Survey on memory-augmented neural networks: Cognitive insights to ai applications. arXiv preprint arXiv:2312.06141, 2023.

Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, et al. Natural questions: a benchmark for question answering research. Transactions of the Association for Computational Linguistics, 7:453–466, 2019.

Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, et al. Retrieval-augmented generation for knowledgeintensive nlp tasks. Advances in neural information processing systems, 33:9459–9474, 2020.

Chengpeng Li, Mingfeng Xue, Zhenru Zhang, Jiaxi Yang, Beichen Zhang, Xiang Wang, Bowen Yu, Binyuan Hui, Junyang Lin, and Dayiheng Liu. Start: Self-taught reasoner with tools. arXiv preprint arXiv:2503.04625, 2025a.

Hongyu Li, Liang Ding, Meng Fang, and Dacheng Tao. Revisiting catastrophic forgetting in large language model tuning. arXiv preprint arXiv:2406.04836, 2024.

Kuan Li, Zhongwang Zhang, Huifeng Yin, Liwen Zhang, Litu Ou, Jialong Wu, Wenbiao Yin, Baixuan Li, Zhengwei Tao, Xinyu Wang, et al. Websailor: Navigating super-human reasoning for web agent. arXiv preprint arXiv:2507.02592, 2025b.

Minghao Li, Yingxiu Zhao, Bowen Yu, Feifan Song, Hangyu Li, Haiyang Yu, Zhoujun Li, Fei Huang, and Yongbin Li. Api-bank: A comprehensive benchmark for tool-augmented llms. arXiv preprint arXiv:2304.08244, 2023.

Xiaoxi Li, Guanting Dong, Jiajie Jin, Yuyao Zhang, Yujia Zhou, Yutao Zhu, Peitian Zhang, and Zhicheng Dou. Search-o1: Agentic search-enhanced large reasoning models. arXiv preprint arXiv:2501.05366, 2025c.

Xinbin Liang, Jinyu Xiang, Zhaoyang Yu, Jiayi Zhang, Sirui Hong, Sheng Fan, and Xiao Tang. Openmanus: An open-source framework for building general ai agents, 2025. URL https://doi.org/10.5281/ zenodo.15186407.

Xuechen Liang, Yangfan He, Yinghui Xia, Xinyuan Song, Jianhui Wang, Meiling Tao, Li Sun, Xinhang Yuan, Jiayi Su, Keqin Li, et al. Self-evolving agents with reflective and memory-augmented abilities. arXiv preprint arXiv:2409.00872, 2024.

Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. Understanding r1-zero-like training: A critical perspective. arXiv preprint arXiv:2503.20783, 2025.

Alex Mallen, Akari Asai, Victor Zhong, Rajarshi Das, Hannaneh Hajishirzi, and Daniel Khashabi. When not to trust language models: Investigating effectiveness and limitations of parametric and non-parametric memories. arXiv preprint arXiv:2212.10511, 7, 2022.

Grégoire Mialon, Clémentine Fourrier, Thomas Wolf, Yann LeCun, and Thomas Scialom. Gaia: a benchmark for general ai assistants. In The Twelfth International Conference on Learning Representations, 2023.

Reiichiro Nakano, Jacob Hilton, Suchir Balaji, Jeff Wu, Long Ouyang, Christina Kim, Christopher Hesse, Shantanu Jain, Vineet Kosaraju, William Saunders, et al. Webgpt: Browser-assisted question-answering with human feedback. arXiv preprint arXiv:2112.09332, 2021.

OpenAI. Deep research system card. Technical report, OpenAI, 2025. URL https: //cdn. openai. com/ deep-research-system-card.pdf.

Long Phan, Alice Gatti, Ziwen Han, Nathaniel Li, Josephina Hu, Hugh Zhang, Chen Bo Calvin Zhang, Mohamed Shaaban, John Ling, Sean Shi, et al. Humanity's last exam. arXiv preprint arXiv:2501.14249, 2025.

Ofir Press, Muru Zhang, Sewon Min, Ludwig Schmidt, Noah A Smith, and Mike Lewis. Measuring and narrowing the compositionality gap in language models. arXiv preprint arXiv:2210.03350, 2022.

Alexander Pritzel, Benigno Uria, Sriram Srinivasan, Adria Puigdomenech Badia, Oriol Vinyals, Demis Hassabis Daan Wierstra, and Charles Blundell. Neural episodic control. In International conference on machine learning, pages 2827–2836. PMLR, 2017.

Cheng Qian, Emre Can Acikgoz, Qi He, Hongru Wang, Xiusi Chen, Dilek Hakkani-Tür, Gokhan Tur, and Heng Ji. Toolrl: Reward is all tool learning needs. arXiv preprint arXiv:2504.13958, 2025.

Jiahao Qiu, Xuan Qi, Tongcheng Zhang, Xinzhe Juan, Jiacheng Guo, Yifu Lu, Yimin Wang, Zixin Yao, Qihan Ren, Xun Jiang, et al. Alita: Generalist agent enabling scalable agentic reasoning with minimal predefinition and maximal self-evolution. arXiv preprint arXiv:2505.20286, 2025.

Brian H Ross. Some psychological results on case-based reasoning. In Proceedings: Case-based reasoning workshop, pages 144–147. Morgan Kaufmann, 1989.

Rana Salama, Jason Cai, Michelle Yuan, Anna Currey, Monica Sunkara, Yi Zhang, and Yassine Benajiba. Meminsight: Autonomous memory augmentation for llm agents. arXiv preprint arXiv:2503.21760, 2025.

Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Eric Hambro, Luke Zettlemoyer, Nicola Cancedda, and Thomas Scialom. Toolformer: Language models can teach themselves to use tools. Advances in Neural Information Processing Systems, 36:68539–68551, 2023.

Wenxuan Shi, Haochen Tan, Chuqiao Kuang, Xiaoguang Li, Xiaozhe Ren, Chen Zhang, Hanting Chen, Yasheng Wang, Lifeng Shang, Fisher Yu, et al. Pangu deepdiver: Adaptive search intensity scaling via open-web reinforcement learning. arXiv preprint arXiv:2505.24332, 2025.

Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao. Reflexion: Language agents with verbal reinforcement learning. Advances in Neural Information Processing Systems, 36:8634 8652, 2023.

Ilia Shumailov, Zakhar Shumaylov, Yiren Zhao, Nicolas Papernot, Ross Anderson, and Yarin Gal. Ai models collapse when trained on recursively generated data. Nature, 631(8022):755–759, 2024.

Barry Smyth and Paul McClave. Similarity vs. diversity. In International conference on case-based reasoning, pages 347–361. Springer, 2001.

Huatong Song, Jinhao Jiang, Yingqian Min, Jie Chen, Zhipeng Chen, Wayne Xin Zhao, Lei Fang, and Ji-Rong Wen. R1-searcher: Incentivizing the search capability in llms via reinforcement learning. arXiv preprint arXiv:2503.05592, 2025.

Larry R Squire, Lisa Genzel, John T Wixted, and Richard G Morris. Memory consolidation. Cold Spring Harbor perspectives in biology, 7(8):a021766, 2015.

Theodore Sumers, Shunyu Yao, Karthik Narasimhan, and Thomas Griffiths. Cognitive architectures for language agents. Transactions on Machine Learning Research, 2023.

Zhiqing Sun, Xuezhi Wang, Yi Tay, Yiming Yang, and Denny Zhou. Recitation-augmented language models. arXiv preprint arXiv:2210.01296, 2022.

Xiangru Tang, Tianrui Qin, Tianhao Peng, Ziyang Zhou, Daniel Shao, Tingting Du, Xinming Wei, Peng Xia, Fang Wu, He Zhu, et al. Agent kb: Leveraging cross-domain experience for agentic problem solving. arXiv preprint arXiv:2507.06229, 2025.

Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. Musique: Multihop questions via single-hop question composition. Transactions of the Association for Computational Linguistics, 10: 539–554, 2022.

Hongru Wang, Cheng Qian, Wanjun Zhong, Xiusi Chen, Jiahao Qiu, Shijue Huang, Bowen Jin, Mengdi Wang, Kam-Fai Wong, and Heng Ji. Otc: Optimal tool calls via reinforcement learning. arXiv preprint arXiv:2504.14870, 2025.

Zora Zhiruo Wang, Jiayuan Mao, Daniel Fried, and Graham Neubig. Agent workflow memory. arXiv preprint arXiv:2409.07429, 2024.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. Advances in neural information processing systems, 35:24824–24837, 2022.

Jason Wei, Nguyen Karina, Hyung Won Chung, Yunxin Joy Jiao, Spencer Papay, Amelia Glaese, John Schulman, and William Fedus. Measuring short-form factuality in large language models. arXiv preprint arXiv:2411.04368, 2024.

Yixuan Weng, Minjun Zhu, Guangsheng Bao, Hongbo Zhang, Jindong Wang, Yue Zhang, and Linyi Yang. Cycleresearcher: Improving automated research via automated review. In The Thirteenth International Conference on Learning Representations, 2025. URL https://openreview.net/forum?id=bjcsVLoHYs.

Nirmalie Wiratunga, Ramitha Abeyratne, Lasal Jayawardena, Kyle Martin, Stewart Massie, Ikechukwu Nkisi-Orji, Ruvan Weerasinghe, Anne Liret, and Bruno Fleisch. Cbr-rag: case-based reasoning for retrieval augmented generation in llms for legal question answering. In International Conference on Case-Based Reasoning, pages 445–460. Springer, 2024.

Qingyun Wu, Gagan Bansal, Jieyu Zhang, Yiran Wu, Beibin Li, Erkang Zhu, Li Jiang, Xiaoyun Zhang, Shaokun Zhang, Jiale Liu, et al. Autogen: Enabling next-gen llm applications via multi-agent conversation. arXiv preprint arXiv:2308.08155, 2023.

Wujiang Xu, Kai Mei, Hang Gao, Juntao Tan, Zujie Liang, and Yongfeng Zhang. A-mem: Agentic memory for 1lm agents. arXiv preprint arXiv:2502.12110, 2025.

Xue Yan, Yan Song, Xidong Feng, Mengyue Yang, Haifeng Zhang, Haitham Bou Ammar, and Jun Wang. Efficient reinforcement learning with large language model priors. The Thirteenth International Conference on Learning Representations(ICLR), 2025.

Yingxuan Yang, Mulei Ma, Yuxuan Huang, Huacan Chai, Chenyu Gong, Haoran Geng, Yuanjian Zhou, Ying Wen, Meng Fang, Muhao Chen, et al. Agentic web: Weaving the next web with ai agents. arXiv preprint arXiv:2507.21206, 2025.

Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W Cohen, Ruslan Salakhutdinov, and Christopher D Manning. Hotpotqa: A dataset for diverse, explainable multi-hop question answering. arXiv preprint arXiv:1809.09600, 2018.

Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. React: Synergizing reasoning and acting in language models. In International Conference on Learning Representations (ICLR), 2023.

Wenhao Yu, Dan Iter, Shuohang Wang, Yichong Xu, Mingxuan Ju, Soumya Sanyal, Chenguang Zhu, Michael Zeng, and Meng Jiang. Generate rather than retrieve: Large language models are strong context generators. arXiv preprint arXiv:2209.10063, 2022.

Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu Lin, Yong-Jin Liu, and Gao Huang. Expel: Llm agents are experiential learners. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, pages 19632–19642, 2024.

Yuxiang Zheng, Dayuan Fu, Xiangkun Hu, Xiaojie Cai, Lyumanshan Ye, Pengrui Lu, and Pengfei Liu. Deepresearcher: Scaling deep research via reinforcement learning in real-world environments. arXiv preprint arXiv:2504.03160, 2025.

Wanjun Zhong, Lianghong Guo, Qiqi Gao, He Ye, and Yanlin Wang. Memorybank: Enhancing large language models with long-term memory. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 38, pages 19724–19731, 2024.

Huichi Zhou, Kin-Hei Lee, Zhonghao Zhan, Yue Chen, and Zhenhao Li. Trustrag: Enhancing robustness and trustworthiness in rag. arXiv preprint arXiv:2501.00879, 2025.

Minjun Zhu, Yixuan Weng, Linyi Yang, and Yue Zhang. Deepreview: Improving llm-based paper review with human-like deep thinking process. arXiv preprint arXiv:2503.08569, 2025a.

Minjun Zhu, Qiujie Xie, Yixuan Weng, Jian Wu, Zhen Lin, Linyi Yang, and Yue Zhang. Ai scientists fail without strong implementation capability. arXiv preprint arXiv:2506.01372, 2025b.

## A. Derivation of the Optimal Policy in Soft-Q Learning

The soft value function over the state s is defined as:

$$
V ^ { \pi } ( s , M ) = \sum _ { c \in M } \mu ( c | s , M ) [ Q ^ { \pi } ( s , M , c ) - \alpha \log \mu ( c | s , M ) ]\tag{17}
$$

The Q function over the state, case pair is defined as:

$$
Q ^ { \pi } ( s , M , c ) = \mathbb { E } _ { a \sim p _ { \mathrm { L L M } } ( \cdot | s , c ) , s ^ { \iota } \sim \mathcal { P } ( \cdot | s , a ) } \left[ r ( s , a ) + \gamma V ^ { \pi } ( s ^ { \iota } , M ^ { \iota } ) \right] ,\tag{18}
$$

Define the visitation frequency over the state, case bank for the policy π as: $\begin{array} { r } { d ^ { \pi } ( s , M ) = \sum _ { t = 0 } ^ { \infty } \gamma ^ { t - 1 } \mathbb { P } ( s _ { t } = } \end{array}$ $s , M _ { t } = M )$ . Then, our goal is to derive the optimal retrieval policy by expected value function:

$$
\begin{array} { r l } & { J _ { \mathrm { M a x E n t } } ( \pi ) = \mathbb { E } _ { ( s , M ) \sim d ^ { \pi } } \left[ V ^ { \pi } ( s , M ) \right] , } \\ & { \quad \quad \quad = \mathbb { E } _ { ( s , M ) \sim d ^ { \pi } } \Bigg [ \displaystyle \sum _ { c \in M } \mu ( c | s , M ) \left[ Q ^ { \pi } ( s , M , c ) - \alpha \log \mu ( c | s , M ) \right] \Bigg ] } \end{array}\tag{19}
$$

For simplicity, let $\mu _ { c } = \mu ( c | s , M )$ and $Q _ { c } = Q ^ { \pi } ( s , M , c )$ , and introduce the Lagrange multiplier λ to constrain that $\sum _ { c } \mu _ { c } = 1$ . Then, for any state, case bank pair, we have the optimisation objective:

$$
\mathcal { I } ( \{ \mu _ { c } \} , \lambda ) = \sum _ { c } \mu _ { c } Q _ { c } - \alpha \sum _ { c } \mu _ { c } \log \mu _ { c } - \lambda ( \sum _ { c } \mu _ { c } - 1 ) ,\tag{20}
$$

whose derivative concerning $\mu _ { c }$ is:

$$
\frac { \partial \mathcal { I } ( \{ \mu _ { c } \} , \lambda ) } { \partial \mu _ { c } } = Q _ { c } - \alpha ( 1 + \log \mu _ { c } ) - \lambda ,\tag{21}
$$

Let $\frac { \partial \mathcal { I } ( \{ \mu _ { c } \} , \lambda ) } { \partial \mu _ { c } } = 0 .$ , then we have:

$$
\begin{array} { c } { { \displaystyle \mu _ { c } = \exp ( \frac { Q _ { c } } { \alpha } - ( \frac { \lambda } { \alpha } + 1 ) ) } } \\ { { \displaystyle = K \exp ( \frac { Q _ { c } } { \alpha } ) , } } \end{array}\tag{22}
$$

where $\begin{array} { r } { K = \exp ( - \frac { \lambda } { \alpha } - 1 ) } \end{array}$ . Thus, by performing the normalisation and shaping the optimal Q, we have:

$$
\mu _ { c } ^ { * } = \frac { \exp ( Q _ { c } ^ { * } / \alpha ) } { \sum _ { c ^ { \prime } } \exp ( Q _ { c ^ { \prime } } ^ { * } / \alpha ) } .\tag{23}
$$

Note that when $\alpha  0$ , the soft Q learning deteriorates to standard Q-learning. The softmax form of the policy is also used in previous LLM-based agents with LLM prior (Yan et al. (2025)).

## B. Analysis of Memory Mechanisms

<table><tr><td>Method</td><td>Kernel</td><td>Neural Q</td><td>Q-Function</td><td>Read</td><td>Write</td><td>Gradient</td></tr><tr><td>Tabular Q-learning</td><td>w/o</td><td>w/o</td><td>Q-Table</td><td>Exact Match</td><td>Eq. (8)</td><td></td></tr><tr><td>Deep Q-learning</td><td>w/o</td><td>w/</td><td>Neural Network</td><td>Eq.(7)</td><td>Eq. (24)</td><td>Eq. (25)</td></tr><tr><td>Neural Episodic Control</td><td>w/</td><td>w/o</td><td>Eq. (9)</td><td>Eq. (7)</td><td>Eq. (10)</td><td>Eq. (11)</td></tr><tr><td>Non-Parametric Memory in Sec. 4</td><td>w/o</td><td>w/o</td><td>w/o</td><td>Eq. (13)</td><td>Eq. (12)</td><td></td></tr><tr><td>Parametric Memory in Sec. 4</td><td>w/o</td><td>w/</td><td>Neural Network</td><td>Eq. (16)</td><td>Eq. (15)</td><td>Eq. (26)</td></tr></table>

Table 7: Detail comparison of memory mechanisms.

Here, we consider several representative memory mechanisms, emphasising their Read and Write operations as summarised in Table 7. Specifically, we discuss tabular and parametric Q-value representations, as well as EC-based methods.

In the tabular setting, the memory maintains an explicit table $Q : \mathcal { S } \times \mathcal { A }  \mathbb { R }$ , where Read is a direct lookup of table $Q ( s , M , a )$ and Write corresponds to updating the entry for the state-action pair after observing a transition, following the standard TD learning in Eq. (8). To extend beyond discrete spaces, deep Q-learning learns the Q function by a neural network $Q ( s , M , a ; \theta )$ , with Read operation sampling cases from the retrieval policy $\mu$ following Eq. (7) and Write operation updates the parameters θ via minimising the TD error:

$$
\mathcal { L } ( \theta ) = \mathbb { E } _ { ( s , c , r , s ^ { \prime } , M , M ^ { \prime } ) } \left[ \left( Q ( s , M , c ; \theta ) - \left[ r + \gamma \alpha \log \sum _ { c ^ { \prime } \in M ^ { \prime } } \exp \left( Q \left( s ^ { \prime } , M ^ { \prime } , c ^ { \prime } ; \bar { \theta } \right) \right) \right] \right) ^ { 2 } \right] ,\tag{24}
$$

where $\bar { \theta }$ is the target Q network. The gradient of the TD learning loss with respect to $\theta$ is given by:

$$
\nabla _ { \theta } \mathcal { L } ( \theta ) = 2 \mathbb { E } _ { ( s , c , r , s ^ { \prime } , M , M ^ { \prime } ) } \left[ \left( Q ( s , M , c ; \theta ) - y \right) \nabla _ { \theta } Q ( s , M , c ; \theta ) \right] ,\tag{25}
$$

where $y = r + \gamma \alpha$ log $\textstyle \sum _ { c ^ { I } \in M ^ { I } } \exp \bigl ( Q ( s ^ { I } , M ^ { I } , c ^ { I } ; \bar { \theta } ) \bigr )$ . This parametric formulation enables generalisation across states and action spaces through the shared parameters θ, in contrast to tabular methods, which only memorise individual entries. However, this benefit comes at the cost of optimisation instability and large data demand, since approximation errors may propagate globally through the parameter space. This limitation motivates the EC-based methods in Section 3, where value estimation is regularised through a learnable kernel (see Eq. (9)). Within this memory design, the Read operation samples cases from the retrieval policy distribution defined in Eq. (7) while the Write operation additionally store $( s , c , Q )$ into an episodic memory and updates the kernel parameters θ by Eq. (10) with gradient in Eq. (11) optimising the weighting function. This approach only parameterises the kernel to regularise the historical Q-values of matched states, thereby ensuring generalisation across the state space while retaining data-efficient adaptation and improved stability compared with deep Q-learning.

In section 4, the CBR agent is implemented as a planner, applying both non-parametric and parametric memory mechanisms. For the non-parametric variant, the Write operation appends each observed case $\left( { { s _ { t } } , { a _ { t } } , { r _ { t } } } \right)$ into the case bank as in Eq.(12), while the Read operation retrieves the most relevant experiences by performing cosine-similarity matching between the current query embedding and stored states, followed by a TopK selection as in Eq. (13). This similarity-based retrieval, without further parameterisation, is a common design in CBR and provides an effective means of reusing past experiences. Alongside the non-parametric approach, the single-step nature of the deep research setting permits fitting a parametric Q-function directly, as the reduced state space substantially lowers data requirements. In the single-step case, the temporal-difference bootstrap vanishes, so the learning objective reduces to Eq.(14). Furthermore, since the reward signal in the deep research scenario is binary, we replace the MSE objective with a CE loss. This choice avoids the vanishing-gradient problem near the boundaries 0 and 1, while providing more numerically stable training signals. Consequently, the final updating objective is reformulated as a binary classification loss in Eq.(15), and the resulting gradient is as follows:

$$
\nabla _ { \theta } \mathcal { L } ( \theta ) = \mathbb { E } _ { ( s , c , r ) } \left[ \frac { Q ( s , c ; \theta ) - r } { Q ( s , c ; \theta ) ( 1 - Q ( s , c ; \theta ) ) } \nabla _ { \theta } Q ( s , c ; \theta ) \right] .\tag{26}
$$

To further stabilise case selection, we also apply a TopK operator in the parametric Read operator Eq. (16) rather than sampling from the retrieval policy $\mu .$

<!-- source: mineru_out/DrKGC/ocr/DrKGC.md -->

# DrKGC: Dynamic Subgraph Retrieval-Augmented LLMs for Knowledge Graph Completion across General and Biomedical Domains

Yongkang Xiao1, Sinian Zhang1, Yi Dai2, Huixue Zhou1, Jue $\mathbf { H o u } ^ { 1 }$ , Jie Ding1, Rui Zhang1

1University of Minnesota, Minneapolis, MN, USA 2University of Michigan, Ann Arbor, MI, USA {xiao0290,ruizhang}@umn.edu

# Abstract

Knowledge graph completion (KGC) aims to predict missing triples in knowledge graphs (KGs) by leveraging existing triples and textual information. Recently, generative large language models (LLMs) have been increasingly employed for graph tasks. However, current approaches typically encode graph context in textual form, which fails to fully exploit the potential of LLMs for perceiving and reasoning about graph structures. To address this limitation, we propose DrKGC (Dynamic Subgraph Retrieval-Augmented LLMs for Knowledge Graph Completion). DrKGC employs a flexible lightweight model training strategy to learn structural embeddings and logical rules within the KG. It then leverages a novel bottom-up graph retrieval method to extract a subgraph for each query guided by the learned rules. Finally, a graph convolutional network (GCN) adapter uses the retrieved subgraph to enhance the structural embeddings, which are then integrated into the prompt for effective LLM finetuning. Experimental results on two general domain benchmark datasets and two biomedical datasets demonstrate the superior performance of DrKGC. Furthermore, a realistic case study in the biomedical domain highlights its interpretability and practical utility.

# 1 Introduction

Knowledge graphs (KGs) are structured representations of real-world facts, typically formulated as a set of triples that consist of entities and their relationships (Nickel et al., 2015; Ji et al., 2021). Biomedical Knowledge Graphs (BKGs) are specialized forms of KGs tailored to the biomedical domain. In a BKG, nodes represent biomedical entities—such as molecules, diseases, and genes—while edges capture various relationships among these entities, typically through functional predicates relevant to the biomedical domain (e.g., "treats," "inhibits," and "causes") (Walsh et al., 2020). BKGs have proved instrumental in numerous biological tasks, including drug repurposing, side-effect prediction, and drug-drug interaction detection (Himmelstein et al., 2017; Zitnik et al. 2018; Lin et al., 2020).

BKGs, like other KGs, often suffer from incompleteness, typically manifested as missing edges between nodes (Chen et al., 2020) . This incompleteness may arise because (1) the facts are absent from the data source, or (2) they remain undiscovered by humans. Such issues are particularly prevalent in BKGs, as their data primarily originates from experimental results, clinical trials, and scientific literature.

Inferring missing facts in knowledge graphs has led to the development of a wide range of Knowledge Graph Completion (KGC) models. These include structure-based methods (e.g., TransE (Bordes et al., 2013) and R-GCN (Schlichtkrull et al., 2018)), rule-based methods (e.g., Neural-LP (Yang et al., 2017)), and text-based methods (e.g., KG-BERT (Yao et al., 2019)). Recently, the advent of generative large language models (LLMs) has given rise to a new class of generation-based KGC approaches. Unlike traditional text-based methods that encode entity and relation descriptions into fixed embeddings, these approaches leverage LLMs to generate missing triples in a sequence-tosequence manner, often relying on prompting or fine-tuning strategies (e.g., KICGPT (Wei et al., 2023), KoPA (Zhang et al., 2024)). Although generation-based methods have shown promise in KGC, they face several key limitations: ① Structural Information Loss: These methods often fail to preserve the rich structural information inherent in knowledge graphs. While graph paths or subgraphs can be encoded as text prompts, overly long inputs introduce noise and increase computational costs. $\pmb { \varrho }$ Static Embedding Limitations: Incorporating structural embeddings into LLMs offers a partial solution but remains limited, as such embeddings are static and do not adapt to the queryspecific context or dynamic subgraph structure. 3 Generic Responses from LLMs: In the absence of additional constraints, LLMs tend to generate generic predictions influenced by pretraining data. This is especially problematic in biomedical KGs, where high-degree entities and many-to-many relations make multiple answers plausible—yet not all are contextually correct or desirable.

To tackle these challenges, we propose Dynamic Subgraph Retrieval-Augmented LLMs for Knowledge Graph Completion (DrKGC). Our approach begins by converting incomplete triples into natural language questions using an automatically generated template lexicon. It then employs lightweight models to learn global structural embeddings of entities, discover logical rules and coarsely rank candidate entities based on their relevance to the query. This anchors the reasoning process in semantic and structural context without requiring long or noisy text prompts $( \pmb { \mathfrak { O } } )$ . To overcome the limitations of static embeddings $( \pmb { \theta } )$ , DrKGC dynamically constructs a query-specific subgraph using retrieved candidates and learned logical rules. This enables the model to focus on relevant local structures and incorporate adaptive, context-aware structural cues during inference. Finally, to mitigate the risk of generic or irrelevant responses $( \pmb { \otimes } )$ , DrKGC restricts the output space by explicitly defining a candidate entity set. The prompt is enriched with both global and local graph signals, guiding the LLM to generate contextually grounded and targeted predictions, especially in cases involving complex, many-to-many relations.

The key contributions of our work are as follows:

• We propose DrKGC, a novel and flexible framework for knowledge graph completion that effectively supports both general KGs and domain BKGs.

• We develop two critical components of DrKGC to effectively integrate graphstructural information into the generative model. Specifically, we extend the standard retrieval-augmented generation to the graph scenario where we leverage logical rules to obtain a local subgraph that represents entities of potential interest. Then, we develop a technique that applies graph convolutional networks to the retrieved subgraphs to further generate local embeddings of entities, effectively supplying structural information for LLM-based prediction.

• We perform comprehensive experiments on both benchmark datasets and biomedical use cases to evaluate the performance of DrKGC and show its significant improvement over state-of-the-art baseline approaches. We further conduct a biomedical case study on drug repurposing to demonstrate the practical applicability of DrKGC.

# 2 Related Work

# 2.1 Structure-based Methods

Structure-based KGC methods leverage the structural information of nodes and edges in large heterogeneous graphs. Early methods learn lowdimensional embeddings for entities and relations based on individual triples—for example, TransE (Bordes et al., 2013) views a relation as a translation from the subject to the object, while RotatE (Sun et al., 2019) extends TransE into a complex space to model symmetric relations. Semantic matching approaches (e.g., ComplEx (Trouillon et al., 2016), DistMult (Yang et al., 2015)) compute the similarity of entity and relation representations. However, these triple-based methods handle each triple independently and ignore higher-order neighborhood information. To address this, GNNbased methods, such as R-GCN (Schlichtkrull et al., 2018) and CompGCN (Vashishth et al., 2020), introduce message passing and neighborhood aggregation to incorporate multi-hop context.

# 2.2 Rule-based Methods

Because two entities in a KG may be linked by a few one-hop paths but numerous multi-hop paths, rule-based methods have emerged to learn probabilistic logic rules from these relation paths for inferring missing triples. For example, Neural-LP (Yang et al., 2017) offers an end-to-end differentiable framework that jointly learns the parameters and structures of first-order logical rules by combining a neural controller with attention and memory, composing differentiable TensorLog operations. NCRL (Cheng et al., 2023) learns logical rules by splitting rule bodies into smaller parts, encoding them via a sliding window, and then merging them recursively with an attention mechanism, achieving efficient and scalable reasoning.

# 2.3 Text-based Methods

Knowledge graphs often include extensive textual information, such as names and descriptions of entities and relations, which text-based methods can exploit using pre-trained language models (PLMs) to predict missing triples. For example, KG-BERT (Yao et al., 2019) computes triple scores by feeding the text of head entities, relations, and tail entities into a BERT model. SimKGC (Wang et al., 2022) applies contrastive learning with three types of negative samples to build more discriminative KGC models. KGLM (Youn and Tagkopoulos, 2023) augments PLMs with entity and relation embeddings that capture KG structural information, further improving link prediction performance.

# 2.4 Generation-based Methods

With the rise of generative large language models (LLMs), generation-based approaches have gained attention by reformulating KGC into a sequenceto-sequence text generation task. These methods still rely on textual information from KGs, but they reframe a KGC query as a natural language question, prompt the LLM for an answer, and map that output back to KG entities. For example, KICGPT (Wei et al., 2023) introduces an in-context learning strategy that uses explicit instructions to guide LLM reasoning. KG-LLM (Yao et al., 2025) applies LLMs for triple classification and relation prediction, highlighting their adaptability to diverse KGC subtasks. KoPA (Zhang et al., 2024) introduces the Knowledge Prefix Adapter to integrate pre-trained structural embeddings into LLMs to enhance structure-aware reasoning. From a prompting perspective, LPNL (Bi et al., 2024) uses a twostage sampling and divide-and-conquer method for scalable link prediction via prompts. KC-GenRea (Wang et al., 2024) reformulates KGC as a LLMbased re-ranking task, and DIFT (Liu et al., 2024) implements KGC using discriminant instructions to finetune LLMs.

# 2.5 Biomedical Knowledge Graph Completion

BKGs have gained substantial attention for modeling structured knowledge in complex biomedical systems. Representative BKGs include Hetionet (Himmelstein et al., 2017), unifying 29 databases into a single network, PharmKG (Zheng et al., 2021), integrating 6 databases plus text-mined knowledge, and PrimeKG (Chandak et al., 2023), a precision medicine—focused graph consolidating

20 resources. For BKGs, KGC is essential in identifying missing triples to generate new hypotheses—for example, ICInet (Zhao et al., 2023) integrates GNNs, biological KGs, and gene expression profiles to predict cancer immunotherapy outcomes, while FuseLinker (Xiao et al., 2024) fuses pre-trained LLM text embeddings with Poincaré graph embeddings for improved GNN-based link prediction in drug repurposing.

# 3 Methodology

In this section, we introduce the proposed DrKGC. We begin with the preliminary and an overview, followed by a detailed description of each component.

# 3.1 Preliminary

Knowledge Graph (KG). A KG (or BKG) can be represented as a directed multigraph, $\mathcal { G } ^ { \mathrm { ~ ~ } } =$ $( \mathcal { E } , \mathcal { R } , \mathcal { T } )$ , where $\mathcal { E }$ is the set of entities, $\mathcal { R }$ is the set of relations and $\mathcal { T } = \{ ( h , r , t ) | h , t \in \mathcal { E } , r \in \mathcal { R } \}$ is the set of triples. Each triple $( h , r , t )$ , with $h$ and $t$ denoting the head and tail entities, and $r$ representing the relation between them, describes a fact in the KG.

Knowledge Graph Completion (KGC). KGC aims to infer novel or missing triples from those already present in the graph. Let triples $\{ ( h ^ { \prime } , r ^ { \prime } , t ^ { \prime } ) | h ^ { \prime } , t ^ { \prime } \in \mathcal { E } , r ^ { \prime } \in \mathcal { R } \}$ , with $( h ^ { \prime } , r ^ { \prime } , t ^ { \prime } ) \notin$ $\tau$ , represent facts that are unobserved in the KG. In this work, we cast KGC as the task of identifying missing entities in incomplete triples $( ? , r _ { q } , t _ { q } )$ and $( h _ { q } , r _ { q } , ? )$ , which are referred to as head prediction and tail prediction, respectively. Here, $h _ { q }$ or $t _ { q }$ is the query entity, and $r _ { q }$ is the query relation.

# 3.2 Overview

For simplicity, we only consider the head prediction scenario for illustration. Figure 1 illustrates the overall framework of DrKGC. DrKGC first employs a Question Generator to convert the incomplete triples $( ? , r _ { q } , t _ { q } )$ into well-formed question $Q$ . Then, a pre-trained lightweight model scores each entity $\{ e \in \mathcal { E } \mid ( e , r _ { q } , t _ { q } ) \not \in \mathcal { T } \}$ for $( ? , r _ { q } , t _ { q } )$ , and selects the top $k$ entities, where $k$ is a hyperparameter, to form a candidates set $C = [ e _ { 1 } , e _ { 2 } , e _ { 3 } , \ldots , e _ { k } ]$ .Subsequently, Subgraph Retriever retrieves a subgraph $G$ based on the query entity $t _ { q }$ , all entities in $C$ and the logic rules of $r _ { q }$ A GCN-based adapter then leverages $G$ to refine the embeddings of the $t _ { q }$ and the entities in $C$ .Finally, the LLM selects the most plausible entity from the $C$ , using both its own knowledge and the structured embeddings, to answer the question $Q$ .

![](D:/VSCODE/mineru_ocr/mineru_out/DrKGC/ocr/images/c292d3a1e28f18704755ace1c2d9446449acac81ca9566ddc9ad3b0cd5c48d97.jpg)  
Figure 1: Overviewof the DrKGC framework. Light-blue arrows denote the dataset-level workflow (run once per KG); black arrows denote the per-triple workflow (run for each incomplete triple).

# 3.3 Question Generator

To more accurately express the relations in the KG and convey the specific functional semantics of relations in BKGs, we reformulate the KGC task into a question-answering paradigm that aligns with LLMs. To achieve this, we introduce a simple yet effective approach comprising two main stages: Template Generation and Question Generation.

Template Generation. For each KG, we conduct a one-time template generation process using GPT's few-shot in-context learning. Specifically, GPT-o1 is provided with a relation's name, its textual description, and a small set of sample triples, and is then instructed to generate a corresponding question template (with a placeholder for the query entity) via pattern induction. After processing each relation, we compile a question-template lexicon $L$ (distinguishing between head and tail predictions) covering the entire relations set. Appendix A.3 shows the lexicon for WN18RR as an example.

Question Generation. After obtaining the lexicon $L$ , we map the query relation $r _ { q }$ to its corresponding question template and then place the query entity $t _ { q }$ into the placeholder position to generate the complete question $Q$ , which can be expressed as $Q = P ( L ( r _ { q } ) , t _ { q } )$ .

# 3.4 Candidate Retriever

To mitigate the issues of an excessively large search space, limited LLM input capacity, and the tendency of LLMs to produce generic responses, we constrain the LLM's input and output using candidates sets. Following prior works (e.g., (Zhang et al., 2024; Wei et al., 2023; Liu et al., 2024)), we employ lightweight KGC methods to produce entity rankings, which are then used to collect candidate entities.

Lightweight Model Training. Unlike previous work, we require more than just entity rankings. Therefore, we train lightweight structure-based models to obtain the structural embeddings of entities and lightweight rule-based models to learn the logical rules of relations in the KG, which guide the subsequent subgraph retrieval. By "lightweight," we refer to simpler, more resource-efficient approaches that do not rely on large-scale pretraining. This process is inherently flexible and any advanced method that can generate structured embeddings and perform rule mining may serve as a substitute. In our implementation, we focus on leveraging open-source methods that have demonstrated strong performance on the KGC task. The best structure-based model, $M _ { S }$ , generates embeddings for all entities, which we denote as the global embeddings ${ \bf E } _ { g l o b a l } = \{ { \bf e } _ { g l o b a l } \ | \ e \in \mathcal { E } \}$ . The best rule-based model, $M _ { R }$ extracts logic rules for each relation. For every relation $r \in \mathcal { R }$ , we denote the corresponding set of rules as $\mathcal { L } _ { r }$ .

Candidates Collection. The best performing lightweight model is used to coarsely rank the candidates. Specifically, for head prediction with $r _ { q }$ and $t _ { q }$ , we replace the head with each entity $\{ e \in \mathcal { E } \mid ( e , r _ { q } , t _ { q } ) \not \in \mathcal { T } \}$ for incomplete triple $( ? , r _ { q } , t _ { q } )$ , and compute a likelihood score for each resulting triple, which reflects its plausibility. The replaced entities in top $k$ triples are then selected to form the candidates set $C = [ e _ { 1 } , e _ { 2 } , e _ { 3 } , \ldots , e _ { k } ]$

# 3.5 Dynamic Subgraph RAG

Retrieval-augmented generation (RAG) integrates retrieval-based methods with generative models to enhance the quality and accuracy of generated text (Lewis et al., 2020). Inspired by this idea, we propose a dynamic subgraph RAG strategy tailored for KGC tasks, which comprises two key components: Dynamic Subgraph Retrieval and Structure-Aware Embedding Enhancement.

Dynamic Subgraph Retrieval. To enable the LLM to select the correct answer from $C$ based on the query entity $t _ { q }$ and query relation $r _ { q }$ , it is crucial to retrieve an informative subgraph to augment the graph context. To this end, we propose a bottom-up dynamic subgraph retrieval scheme, which is dynamic in that it does not mechanically retrieve the subgraph solely based on the $t _ { q }$ and $r _ { q }$ but rather adapts to variable candidates sets. Specifically, we first retrieve the shortest paths connecting each $e \in C$ to the $t _ { q }$ to ensure that both the $t _ { q }$ and all candidate entities $e \in C$ are included in the subgraph $G$ and guarantee connectivity. Next, we sort the logical rules in $\mathcal { L } _ { r _ { q } }$ by their assigned confidence scores and sequentially use them to search the paths from the $e \in C$ to $t _ { q }$ , thereby enriching the subgraph. This process continues until the number of triples reaches a preset threshold $\tau$ , which serves to constrain the subgraph's size. Finally, if the number of triples remains below $\tau$ after these steps, we augment the subgraph with additional triples connected to other entities from $e \in C$ and $t _ { q }$ via the $r _ { q }$ and its logical rules. More details are provided in Appendix A.4.

# Structure-Aware Embedding Enhancement.

Unlike traditional RAG, integrating structured subgraphs directly into the prompts is challenging. Even if described in text, much of the structural information is lost, and the text may be excessively long due to the richness of the subgraphs. To overcome this limitation, we exploit the subgraph's structural information to vectorize the graph context. We refer to the resulting embeddings as local embeddings ${ \bf E } _ { l o c a l } = \{ { \bf e } _ { l o c a l } \ | \ e \in \mathcal { E } \}$ .

To obtain local embeddings and enhance the overall structural representation, we design a graph convolutional network (GCN)-based adapter. It comprises a low-dimensional relational GCN and a subsequent adapter that projects the resulting vectors to the LLM input layer's dimensionality. Specifically, for each query subgraph, the GCN is initialized with the global embeddings of all entities and then updates these representations via the neighborhood aggregation mechanism to produce the local embeddings. We concatenate the global and local embeddings to form the final enhanced structural embedding, i.e., ${ \bf e } _ { e n h a n c e } =$ $[ \mathbf { e } _ { g l o b a l } ; \mathbf { e } _ { l o c a l } ]$ . To reduce computational overhead for graphs, GCN computations are performed in a low-dimensional space. Consequently, we employ an adapter to map the resulting structural embeddings to the LLM input dimension for seamless integration. During LoRA fine-tuning, we allow gradients to flow through the entire model, including the GCN adapter.

# 3.6 Prompt Template

Appendix A.2 presents the detailed prompt template. In summary, for each queried incomplete triple, our prompt comprises the following components: the instruction $I$ for KGC; the candidates set $C$ ; special [Placeholder] tokens for the structured embeddings, which are replaced by the actual enhanced structural embeddings of $t _ { q }$ and each $e \in C$ after token vectorization; and the question $Q$ generated by the Question Generator.

# 4 Experiments

# 4.1 Experiment Setup

Dataset. We evaluate our proposed method on two benchmark KG datasets, WN18RR (Dettmers et al., 2018) and FB15k-237 (Toutanova et al., 2015), and two widely used BKG datasets, PharmKG (Zheng et al., 2021) and PrimeKG (Chandak et al., 2023). Dataset statistics, detailed descriptions and processing procedures are provided in Appendix A.1.

Baseline Methods. For the KG and BKG datasets, we selected two sets of baselines.

(1) For the WN18RR and FB15k-237, we consider baselines spanning multiple categories: structure-based methods: TransE (Bordes et al.,

<table><tr><td rowspan="2" colspan="2">Methods</td><td colspan="4">WN18RR</td><td colspan="4">FB15k-237</td></tr><tr><td>MRR</td><td>Hits@1</td><td>Hits@3</td><td>Hits@10</td><td>MRR</td><td>Hits@1</td><td>Hits@3</td><td>Hits@10</td></tr><tr><td rowspan="4">Structure-based</td><td>TransE</td><td>0.243</td><td>0.043</td><td>0.441</td><td>0.532</td><td>0.279</td><td>0.198</td><td>0.376</td><td>0.441</td></tr><tr><td>DistMult</td><td>0.444</td><td>0.412</td><td>0.470</td><td>0.504</td><td>0.281</td><td>0.199</td><td>0.301</td><td>0.446</td></tr><tr><td>RotatE</td><td>0.476</td><td>0.428</td><td>0.492</td><td>0.571</td><td>0.338</td><td>0.241</td><td>0.375</td><td>0.533</td></tr><tr><td>CompGCN</td><td>0.479</td><td>0.443</td><td>0.494</td><td>0.546</td><td>0.355</td><td>0.264</td><td>0.390</td><td>0.535</td></tr><tr><td rowspan="3">Rule-based</td><td>Neural-LP</td><td>0.381</td><td>0.368</td><td>0.386</td><td>0.408</td><td>0.237</td><td>0.173</td><td>0.259</td><td>0.361</td></tr><tr><td>Logic</td><td>0.470</td><td>0.443</td><td></td><td>0.537</td><td>0.310</td><td>0.203</td><td></td><td>0.501</td></tr><tr><td>NCRL</td><td>0.670</td><td>0.563</td><td></td><td>0.850</td><td>0.300</td><td>0.209</td><td>−</td><td>0.473</td></tr><tr><td rowspan="4">Text-based</td><td>KG-BERT</td><td>0.216</td><td>0.041</td><td>0.302</td><td>0.524</td><td>—</td><td></td><td></td><td>0.420</td></tr><tr><td>SimKGC</td><td>0.671</td><td>0.595</td><td>0.719</td><td>0.802</td><td>0.336</td><td>0.249</td><td>0.362</td><td>0.511</td></tr><tr><td>KGLM</td><td>0.467</td><td>0.330</td><td>0.538</td><td>0.741</td><td>0.298</td><td>0.200</td><td>0.314</td><td>0.468</td></tr><tr><td>GHN</td><td>0.678</td><td>0.596</td><td>0.719</td><td>0.821</td><td>0.339</td><td>0.251</td><td>0.364</td><td>0.518</td></tr><tr><td rowspan="3">Generation-based</td><td>KICGPT</td><td>0.564</td><td>0.478</td><td>0.612</td><td>0.677</td><td>0.412</td><td>0.327</td><td>0.448</td><td>0.554</td></tr><tr><td>COSIGN</td><td>0.641</td><td>0.610</td><td>0.654</td><td>0.715</td><td>0.368</td><td>0.315</td><td>0.434</td><td>0.520</td></tr><tr><td>DIFT</td><td>0.686</td><td>0.616</td><td>0.730</td><td>0.806</td><td>0.439</td><td>0.364</td><td>0.468</td><td>0.586</td></tr><tr><td rowspan="2">Hybrid</td><td>StAR</td><td>0.551</td><td>0.459</td><td>0.594</td><td>0.732</td><td>0.365</td><td>0.266</td><td>0.404</td><td>0.562</td></tr><tr><td>CoLE</td><td>0.587</td><td>0.532</td><td>0.608</td><td>0.694</td><td>0.389</td><td>0.294</td><td>0.430</td><td>0.574</td></tr><tr><td colspan="2">DrKGC (Ours)</td><td>0.716</td><td>0.654</td><td>0.757</td><td>0.813</td><td>0.472</td><td>0.406</td><td>0.498</td><td>0.599</td></tr><tr><td colspan="2">Methods</td><td colspan="4">PharmKG</td><td colspan="4">PrimeKG</td></tr><tr><td rowspan="5"></td><td></td><td>MRR</td><td>Hits@1</td><td>Hits@3</td><td>Hits@10</td><td>MRR</td><td>Hits@ 1</td><td>Hits@3</td><td>Hits@10</td></tr><tr><td>TransE</td><td>0.091</td><td>0.034</td><td>0.092</td><td>0.198</td><td>0.281</td><td>0.194</td><td>0.315</td><td>0.451</td></tr><tr><td>RotatE</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.382</td><td>0.285</td><td>0.419</td><td>0.88</td></tr><tr><td>DistMult</td><td>0.063</td><td>0.024</td><td>0.058</td><td>0.133</td><td>0.212</td><td>0.148</td><td>0.238</td><td>0.341</td></tr><tr><td>ComplEx</td><td>0.075</td><td>0.030</td><td>0.071</td><td>0.155</td><td>0.204</td><td>0.141</td><td>0.266</td><td>0.340</td></tr><tr><td>R-GN HRGAT</td><td></td><td>0.067 0.027</td><td>0.062</td><td></td><td>0.139</td><td>0.640</td><td>0.569</td><td>0.680</td><td>0.761</td></tr><tr><td colspan="2"></td><td>0.154</td><td>0.075</td><td>0.172</td><td>0.315</td><td>00.43</td><td>00.347</td><td>0.489</td><td>0.637</td></tr><tr><td colspan="2">DrKGC (Ours)</td><td>0.266</td><td>0.183</td><td>0.293</td><td>0.436</td><td>0.658</td><td>0.592</td><td>0.705</td><td>0.770</td></tr></table>

Table 1: Comparison of DrKGC (using Llama-3-8B) and baselines on WN18RR, FB15k-237, PharmKG and PrimeKG. For each metric, the best performance is highlighted in bold, and the second-best is underlined.

2013), DistMult (Yang et al., 2015), RotatE (Sun et al., 2019) and CompGCN (Vashishth et al., 2020); rule-based methods: Neural-LP (Yang et al., 2017), RLogic (Cheng et al., 2022), and NCRL (Cheng et al., 2023); text-based methods: KG-BERT (Yao et al., 2019), SimKGC (Wang et al., 2022), KGLM (Youn and Tagkopoulos, 2023) and GHN (Qiao et al., 2023); generation-based methods: KICGPT (Wei et al., 2023), COSIGN (Li et al., 2024) and DIFT (Liu et al., 2024); and hybrid methods: StAR (Wang et al., 2021) and CoLE (Liu et al., 2022). The baseline comparisons in this paper are based on the reported performance values of these methods.

(2) Since textual information essential for textand generation-based methods is often sparse and unbalanced in BKGs, we focus on structurebased methods on PharmKG and PrimeKG, including TransE, RotatE, DistMult, ComplEx, R-GCN (Schlichtkrull et al., 2018), and HRGAT (Liang et al., 2023), all of which are widely used as baselines for link prediction tasks on BKGs. The baseline performance for PharmKG is taken from the values reported in the original PharmKG (Zheng et al., 2021) paper; while for PrimeKG, the baseline comparisons were conducted by ourselves.

Implementation Details. In the lightweight model training stage, we trained NCRL to mine logical rules for the four datasets. For global structural embeddings, we employed RotatE for WN18RR and FB15k-237, and HRGAT for PharmKG, with hyperparameters consistent with the original publications. For PrimeKG, we used R-GCN with our optimal hyperparameter settings to obtain global embeddings. For WN18RR and FB15k-237, we additionally utilize the ranking results from SimKGC and CoLE, whereas, for PharmKG and PrimeKG, we directly employ HRGAT and R-GCN for ranking. The candidates set size is set at 20. For the finetuning stage, we compared Llama-3-8B (Dubey et al., 2024), Llama-3.2-3B (Dubey et al., 2024), MedLlama-3-8B (johnsnowlabs, 2024) and Mistral-7B (Jiang et al., 2023) as our LLMs. We employed LoRA for efficient parameter tuning, with the primary hyperparameters set to $r = 3 2$ , $\alpha = 3 2$ , a dropout rate of 0.1 and a learning rate of $2 \times 1 0 ^ { - 4 }$ . Model performance was evaluated using rankingbased metrics, including Mean Reciprocal Rank (MRR) and Hits $@ 1$ , Hits $@ 3$ , and Hits $@ 1 0$ under the "filtered" setting (Bordes et al., 2013). Additional training details are in Appendix A.5.

All experiments were conducted on an AMD EPYC 7763 64-Core CPU, an NVIDIA A100- SXM4-40GB GPU (CUDA 12.4), and Rocky Linux 8.10.

# 4.2 Main Results

Table 1 shows that DrKGC achieves state-ofthe-art performance on WN18RR, FB15k-237, PharmKG, and PrimeKG across most metrics. On WN18RR, although DrKGC trails NCRL and GHN in Hits $@ 1 0$ , it outperforms all generation-based methods. For example, compared with DIFT (Liu et al., 2024) which also uses SimKGC as a ranker, DrKGC improves MRR by $4 . 3 7 \%$ and $\mathrm { H i t s } @ 1$ by $6 . 1 7 \%$ The gap with the top-performing text-based GHN in Hits $@ 1 0$ is also minimal $( - 0 . 9 7 \% )$ .

For F $3 1 5 \mathrm { k } { - } 2 3 7$ , DrKGC outperforms all baselines on every metric, with improvements of $7 . 5 \%$ in MRR and $1 1 . 4 \%$ in Hits $@ 1$ Given FB15k-237's diverse set of relations and semantic patterns, these results underscore the ability of DrKGC to capture heterogeneous relational structures and semantic nuances.

to select the correct answer directly from the candidates set without any structural reference. The significant performance decline observed for both KGs and BKGs confirms the importance of incorporating structural information into LLM predictions. Finally, we omitted the question template and instead directly instructed the LLM to complete the incomplete triple. While it resulted in only a slight performance drop on KGs, it had a substantial impact on BKGs. This can be attributed to the fact that relations in BKGs are inherently functional and mechanistic; for instance, asking the LLM "What gene causes Parkinson's disease?" provides clearer instruction than simply prompting it to complete an incomplete triple such as (?, causes, Parkinson's disease).

Table 2: Ablation study results on four datasets.   

<table><tr><td rowspan="2">w/o</td><td colspan="2">WN18RR</td><td colspan="2">FB15k-237</td></tr><tr><td>MRR (∆%)</td><td>Hits@1 (∆%)</td><td>MRR (∆%)</td><td>Hits@1 (∆%)</td></tr><tr><td>rules</td><td>0.684 ( -4.47)</td><td>0.612 ( -6.42)</td><td>0.448 (-5.08)</td><td>0.375 (-7.64)</td></tr><tr><td>local embedding</td><td>0.676 ( -5.59)</td><td>0.596 (-8.87)</td><td>0.439 ( -6.99)</td><td>0.361 (-11.1)</td></tr><tr><td>embedding</td><td>0.669 ( -6.56)</td><td>0.582 ( -11.0)</td><td>0.433 (-8.26)</td><td>0.351 ( -13.5)</td></tr><tr><td>question template</td><td>0.711 (-0.70)</td><td>0.647 ( -1.07)</td><td>0.469 (-0.64)</td><td>0.401 (-1.23)</td></tr><tr><td>DrKGC (raw)</td><td>0.716</td><td>0.654</td><td>0.472</td><td>0.406</td></tr><tr><td rowspan="2">w/o</td><td colspan="2">PharmKG</td><td colspan="2">PrimeKG</td></tr><tr><td>MRR (∆%)</td><td>Hits@1 (∆%)</td><td>MRR (∆%)</td><td>Hits@1 (∆%)</td></tr><tr><td>rules</td><td>0.264 ( -0.75)</td><td>0.181 (-1.09)</td><td>0.648 ( -1.52)</td><td>0.578 ( -2.36)</td></tr><tr><td>local embedding</td><td>0.261 ( -0.88)</td><td>0.176 (-3.83)</td><td>0.631 (-4.10)</td><td>0.539 (-8.95)</td></tr><tr><td>embedding</td><td>0.260 ( -2.26)</td><td>0.174 (-4.92)</td><td>0.619 (-5.93)</td><td>0.510 ( -13.9)</td></tr><tr><td>question template</td><td>0.258 ( -3.01)</td><td>0.172 ( -6.01)</td><td>0.613 ( -6.83)</td><td>0.510 ( -13.9)</td></tr><tr><td>DrKGC (raw)</td><td>0.266</td><td>0.183</td><td>0.658</td><td>0.592</td></tr></table>

On PharmKG and PrimeKG, DrKGC consistently outperforms all baselines, demonstrating that even though BKGs lack extensive text information and LLMs are not pre-trained on specialized biomedical corpora, DrKGC can still achieve strong results by leveraging semantic understanding together with structural embeddings.

# 4.3 Ablation Studies

We conducted ablation studies on all four datasets to assess the contribution of each component in DrKGC, with the results presented in Table 2. In the first ablation study, we removed the rule restrictions during subgraph retrieval. The results show that DrKGC's performance declined across all four datasets, with a more pronounced drop in KGs than in BKGs. In the second study, we eliminated local embeddings and relied solely on global embeddings as the structural reference for entities. This change also led to performance degradation on all datasets. In the third study, we removed the structural embeddings entirely, forcing the LLM

# 4.4 DrKGC under Complex Conditions

To further verify DrKGC's robustness, we evaluated both its inductive prediction capability and its resilience under noisy conditions on WN18RR. Specifically, for the inductive setting, we extracted all test triples whose entities or relation never appear in the training set and measured DrKGC's performance on those unseen-entity cases. For the noise experiment, we replaced a fixed proportion of triples in the training set with random negative triples and then assessed the resulting impact on DrKGC's metrics. The results are summarized in Figure 2. Under the inductive setting, our model experiences only modest performance drops (MRR: $- 5 . 4 \%$ ; Hits $@ 1$ : $- 6 . 7 \% )$ , and even when injecting noise into $2 0 \%$ of the KG, the reductions in MRR and Hits $@ 1$ remain limited to $- 7 . 9 \%$ and $- 7 . 6 \%$ respectively, demonstrating DrKGC's robustness.

# 4.5 Subgraph Size Sensitivity Analysis

We examine how varying the threshold $\tau$ , which controls subgraph size, affects model performance and efficiency on WN18RR. The results are presented in Figure 3. As $\tau$ increases, model performance initially improves and then declines, with optimal results observed at $\tau = 1 0 0$ (our chosen hyperparameter) or 125; conversely, runtime grows linearly with $\tau$ . The performance trend is reasonable: a smaller $\tau$ restricts the information available in the subgraph, whereas an excessively large $\tau$ admits paths from low-confidence rules that degrade the quality of the local embeddings.

![](D:/VSCODE/mineru_ocr/mineru_out/DrKGC/ocr/images/3139b389261be75938ecfe323204a2845d944693a657e48bc40178eea54c722a.jpg)  
Figure 2: Robustness evaluation on WN18RR. (a) Comparison of evaluation metrics under the inductive setting versus the overall test set. (b) Impact of proportional noise addition on model performance.

![](D:/VSCODE/mineru_ocr/mineru_out/DrKGC/ocr/images/a3332e3786118c5ab06724ce3d33170bbeb80a5416a40af3e646806f115b4ba2.jpg)  
Figure 3: Impact of $\tau$ on DrKGC Performance and time consumption on WN18RR.

# 4.6 Analysis of LLM Selection

In this section, we further investigate the impact of employing other different LLMs within DrKGC on prediction performance. In addition to Llama-3-8B, we compare Mistral-7B and a biomedicalfocused instruction-tuning variant, MedLlama-3- 8B. The results of replacing the LLM component in DrKGC are presented in Figure 4. Overall, Llama-3-8B delivers the best performance, while Mistral-7B underperforms, despite achieving the highest Hits $@ 1 0$ on FB15k-237. Notably, MedLlama-3-8B performs slightly worse than Llama-3-8B even on two BKGs, only outperforming in Hits $@ 1$ on PharmKG. This suggests that domain-specific

LLMs like MedLlama-3, though enriched with biomedical knowledge, may not generalize well to structured relational reasoning tasks such as KGC. MedLlama-3 is primarily optimized for biomedical question answering and clinical text generation, rather than for link prediction or graph-based inference, which limits its effectiveness in this setting. This also demonstrates the benefit of DrKGC's structure-aware design.

![](D:/VSCODE/mineru_ocr/mineru_out/DrKGC/ocr/images/9ce74184b73a5c06e98c8761276fffc5078f4a0d9da94be767d55cc56fd28a6f.jpg)  
Figure 4: Comparison of DrKGC performance using different LLMs across four datasets.

# 4.7 Case Study

To illustrate the practical utility of our approach, we conducted a drug repurposing case study for "breast cancer" using the PrimeKG dataset. In this study, we defined "Breast Cancer" as the query entity and "indication" as the query relation for head prediction. Recognizing that multiple drugs may be effective in treating breast cancer, we employed DrKGC to generate the top 10 predictions. This process was executed iteratively.

To validate our results, we conducted a manual evaluation by clinical trials and published literature (Zheng et al., 2021; Xiao et al., 2024). Specifically, if a predicted drug is documented on ClinicalTrials.gov, we record the corresponding NCT ID as evidence. If not, we search PubMed for supporting literature and record the corresponding PMID. In the absence of evidence from either source, "No evidence found" is recorded.

Table 3 shows the drug repurposing prediction results. Figure 5 illustrates a portion of the retrieved subgraph from the first prediction iteration, where three drugs—Troglitazone, Rosiglitazone, and Cardarine—share mechanism paths that are multi-hop connected to the breast cancer entity. Consider the paths "Troglitazone—PPARDbreast cancer" and "TroglitazonePPARDHDAC7breast cancer": Troglitazone targets PPARD, a druggable protein and a key molecular target in metastatic cancer (Zuo et al., 2017), and PPARD also interacts with HDAC7, which regulates genes critical for tumor growth and the maintenance of cancer stem cells (Caslini et al., 2019). This mechanistic insight provided by DrKGC's subgraph both supports and explains its biomedical predictions.

Table 3: Top 10 predicted drugs for Breast Cancer.   

<table><tr><td></td><td>Predicted Drugs</td><td>Evidence Source</td><td>PMID or NCT ID</td></tr><tr><td>1</td><td>Enzalutamide</td><td>Clinical Trial</td><td>NCT02750358</td></tr><tr><td>2</td><td>Troglitazone</td><td>Literature</td><td>31894283</td></tr><tr><td>3</td><td>Rosiglitazone</td><td>Clinical Trial</td><td>NCT00933309</td></tr><tr><td>4</td><td>Dichloroacetic Acid</td><td>Clinical Trial</td><td>NCT01029925</td></tr><tr><td>5</td><td>GTI 2040</td><td>Clinical Trial</td><td>NCT00068588</td></tr><tr><td>6</td><td>Uridine Monophosphate</td><td>Literature</td><td>32382150</td></tr><tr><td>7</td><td>Nimesulide</td><td>Clinical Trial</td><td>NCT01500577</td></tr><tr><td>8</td><td>Cardarine</td><td>Literature</td><td>15126355</td></tr><tr><td>9</td><td>Drospirenone</td><td>Clinical Trial</td><td>NCT00676065</td></tr><tr><td>10</td><td>Vitamin A</td><td>Literature</td><td>34579037</td></tr></table>

![](D:/VSCODE/mineru_ocr/mineru_out/DrKGC/ocr/images/4b0fba842ce50b8c489dd3cfc5e31eaaee3a0405cee3bd38624b1101b3b9b0d0.jpg)  
Figure 5: Example of multi-hop mechanism paths from drugs to Breast Cancer: purple, blue, and orange nodes represent drugs, diseases, and genes/proteins.

interpretability, which is particularly valuable for biomedical applications.

# 6 Limitations

DrKGC relies on fine-tuning large language models, a process that is computationally intensive, and its performance is inherently constrained by the current capabilities of LLMs and lightweight models. Future work will focus on optimizing fine-tuning efficiency, enhancing LLM performance, and exploring extensions to other graph tasks such as reasoning and question answering. Moreover, retrieving more informative subgraphs may present additional challenges. In this work, we adopt a lightweight heuristic graph retrieval method; however, more rigorous rule-based detection and filtering techniques, as well as alternative subgraph strategies, such as learning-driven subgraph retrieval, merit further investigation. We plan to explore these more sophisticated approaches in future research.

# Acknowledgments

This work was supported by the National Institutes of Health's National Center for Complementary and Integrative Health under grant numbers R01AT009457 and U01AT012871, the National Institute on Aging under grant number R01AG078154, the National Cancer Institute under grant number R01CA287413, the National Institute of Diabetes and Digestive and Kidney Diseases under grant number R01DK115629, and the National Institute on Minority Health and Health Disparities under grant number 1R21MD019134-01. The content is solely the responsibility of the authors and does not represent the official views of the National Institutes of Health.

# 5 Conclusion

In this paper, we propose a novel KGC framework, DrKGC. DrKGC fully exploits graph context information and flexibly integrates mechanisms such as dynamic subgraph information aggregation, embedding injection, and RAG, overcoming the limitations of previous generation-based methods in structural information loss, static entity representations, and generic LLM responses. Experimental results demonstrate that DrKGC achieves state-ofthe-art performance on general KGs and performs exceptionally well on domain-specific KGs such as BKGs. By capturing graph context to generate informative subgraphs, DrKGC also enhances model

# References

Baolong Bi, Shenghua Liu, Yiwei Wang, Lingrui Mei, and Xueqi Cheng. 2024. Lpnl: Scalable link prediction with large language models. In Findings of the Association for Computational Linguistics ACL 2024, pages 36153625.

Kurt Bollacker, Colin Evans, Praveen Paritosh, Tim Sturge, and Jamie Taylor. 2008. Freebase: a collaboratively created graph database for structuring human knowledge. In Proceedings of the 2008 ACM SIG-MOD international conference on Management of data, pages 12471250.

Antoine Bordes, Nicolas Usunier, Alberto Garcia-Duran, Jason Weston, and Oksana Yakhnenko.

2013. Translating embeddings for modeling multirelational data. Advances in neural information processing systems, 26.

Corrado Caslini, Sunhwa Hong, Yuguang J Ban, Xi S Chen, and Tan A Ince. 2019. Hdac7 regulates histone 3 lysine 27 acetylation and transcriptional activity at super-enhancer-associated genes in breast cancer stem cells. Oncogene, 38(39):65996614.

Payal Chandak, Kexin Huang, and Marinka Zitnik. 2023. Building a knowledge graph to enable precision medicine. Scientific Data, 10(1):67.

Zhe Chen, Yuehan Wang, Bin Zhao, Jing Cheng, Xin Zhao, and Zongtao Duan. 2020. Knowledge graph completion: A review. Ieee Access, 8:192435- 192456.

Kewei Cheng, Nesreen Ahmed, and Yizhou Sun. 2023. Neural compositional rule learning for knowledge graph reasoning. In The Eleventh International Conference on Learning Representations.

Kewei Cheng, Jiahao Liu, Wei Wang, and Yizhou Sun. 2022. Rlogic: Recursive logical rule learning from knowledge graphs. In Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pages 179189.

Tim Dettmers, Pasquale Minervini, Pontus Stenetorp, and Sebastian Riedel. 2018. Convolutional 2d knowledge graph embeddings. In Proceedings of the AAAI conference on artificial intelligence, volume 32.

Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. 2024. The llama 3 herd of models. arXiv preprint arXiv:2407.21783.

Daniel Scott Himmelstein, Antoine Lizee, Christine Hessler, Leo Brueggeman, Sabrina L Chen, Dexter Hadley, Ari Green, Pouya Khankhanian, and Sergio E Baranzini. 2017. Systematic integration of biomedical knowledge prioritizes drugs for repurposing. Elife, 6:e26726.

Shaoxiong Ji, Shirui Pan, Erik Cambria, Pekka Marttinen, and S Yu Philip. 2021. A survey on knowledge graphs: Representation, acquisition, and applications. IEEE transactions on neural networks and learning systems, 33(2):494514.

Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. 2023. Mistral 7b. arXiv preprint arXiv:2310.06825.

johnsnowlabs. 2024. Jsl-medllama-3-8b-v2.0. https://huggingface.co/johnsnowlabs/ JSL-MedLlama-3-8B-v2.0. Accessed: 2024-12- 21.

Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, et al. 2020. Retrieval-augmented generation for knowledge-intensive nlp tasks. Advances in Neural Information Processing Systems, 33:94599474.

Jinpeng Li, Hang Yu, Xiangfeng Luo, and Qian Liu. 2024. Cosign: Contextual facts guided generation for knowledge graph completion. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pages 16691682.

Shuang Liang, Anjie Zhu, Jiasheng Zhang, and Jie Shao. 2023. Hyper-node relational graph attention network for multi-modal knowledge graph completion. ACM Trans. Multimedia Comput. Commun. Appl., 19(2).

Xuan Lin, Zhe Quan, Zhi-Jie Wang, Tengfei Ma, and Xiangxiang Zeng. 2020. Kgnn: Knowledge graph neural network for drug-drug interaction prediction. In IJCAI, volume 380, pages 27392745.

Yang Liu, Zequn Sun, Guangyao Li, and Wei Hu. 2022. I know what you do not know: Knowledge graph embedding via co-distillation learning. In Proceedings of the 31st ACM International Conference on Information & Knowledge Management, CIKM '22, page 13291338, New York, NY, USA. Association for Computing Machinery.

Yang Liu, Xiaobin Tian, Zequn Sun, and Wei Hu. 2024. Finetuning generative large language models with discrimination instructions for knowledge graph completion. In International Semantic Web Conference, pages 199217. Springer.

George A Miller. 1995. Wordnet: a lexical database for english. Communications of the ACM, 38(11):3941.

Maximilian Nickel, Kevin Murphy, Volker Tresp, and Evgeniy Gabrilovich. 2015. A review of relational machine learning for knowledge graphs. Proceedings of the IEEE, 104(1):1133.

Zile Qiao, Wei Ye, Dingyao Yu, Tong Mo, Weiping Li, and Shikun Zhang. 2023. Improving knowledge graph completion with generative hard negative mining. In Findings of the Association for Computational Linguistics: ACL 2023, pages 58665878, Toronto, Canada. Association for Computational Linguistics.

Michael Schlichtkrull, Thomas N Kipf, Peter Bloem, Rianne Van Den Berg, Ivan Titov, and Max Welling. 2018. Modeling relational data with graph convolutional networks. In The semantic web: 15th international conference, ESWC 2018, Heraklion, Crete, Greece, June 37, 2018, proceedings 15, pages 593 607. Springer.

Zhiqing Sun, Zhi-Hong Deng, Jian-Yun Nie, and Jian Tang. 2019. Rotate: Knowledge graph embedding by relational rotation in complex space. In International Conference on Learning Representations.

Kristina Toutanova, Danqi Chen, Patrick Pantel, Hoifung Poon, Pallavi Choudhury, and Michael Gamon. 2015. Representing text for joint embedding of text and knowledge bases. In Proceedings of the 2015 conference on empirical methods in natural language processing, pages 14991509.

Théo Trouillon, Johannes Welbl, Sebastian Riedel, Éric Gaussier, and Guillaume Bouchard. 2016. Complex embeddings for simple link prediction. In International conference on machine learning, pages 2071 2080. PMLR.

Shikhar Vashishth, Soumya Sanyal, Vikram Nitin, and Partha Talukdar. 2020. Composition-based multirelational graph convolutional networks. In International Conference on Learning Representations.

Brian Walsh, Sameh K Mohamed, and Vít Nováek. 2020. Biokg: A knowledge graph for relational learning on biological data. In Proceedings of the 29th ACM International Conference on Information & Knowledge Management, pages 31733180.

Bo Wang, Tao Shen, Guodong Long, Tianyi Zhou, Ying Wang, and Yi Chang. 2021. Structure-augmented text representation learning for efficient knowledge graph completion. In Proceedings of the Web Conference 2021, pages 17371748.

Liang Wang, Wei Zhao, Zhuoyu Wei, and Jingming Liu. 2022. Simkgc: Simple contrastive knowledge graph completion with pre-trained language models. In Proceedings of the 6Oth Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 42814294.

Yilin Wang, Minghao Hu, Zhen Huang, Dongsheng Li, Dong Yang, and Xicheng Lu. 2024. KC-GenRe: A knowledge-constrained generative re-ranking method based on large language models for knowledge graph completion. In Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024), pages 96689680, Torino, Italia. ELRA and ICCL.

Yanbin Wei, Qiushi Huang, Yu Zhang, and James Kwok. 2023. KICGPT: Large language model with knowledge in context for knowledge graph completion. In Findings of the Association for Computational Linguistics: EMNLP 2023, pages 86678683, Singapore. Association for Computational Linguistics.

Yongkang Xiao, Sinian Zhang, Huixue Zhou, Mingchen Li, Han Yang, and Rui Zhang. 2024. Fuselinker: Leveraging llm's pre-trained text embeddings and domain knowledge to enhance gnn-based link prediction on biomedical knowledge graphs. Journal of Biomedical Informatics, 158:104730.

Bishan Yang, Scott Wen-tau Yih, Xiaodong He, Jianfeng Gao, and Li Deng. 2015. Embedding entities and relations for learning and inference in knowledge bases. In Proceedings of the International Conference on Learning Representations (ICLR) 2015.

Fan Yang, Zhilin Yang, and William W Cohen. 2017. Differentiable learning of logical rules for knowledge base reasoning. Advances in neural information processing systems, 30.

Liang Yao, Chengsheng Mao, and Yuan Luo. 2019. Kgbert: Bert for knowledge graph completion. arXiv preprint arXiv:1909.03193.

Liang Yao, Jiazhen Peng, Chengsheng Mao, and Yuan Luo. 2025. Exploring large language models for knowledge graph completion. In ICASSP 2025-2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 15. IEEE.

Jason Youn and Ilias Tagkopoulos. 2023. KGLM: Integrating knowledge graph structure in language models for link prediction. In Proceedings of the 12th Joint Conference on Lexical and Computational Semantics (\*SEM 2023), pages 217224, Toronto, Canada. Association for Computational Linguistics.

Yichi Zhang, Zhuo Chen, Lingbing Guo, Yajing Xu, Wen Zhang, and Huajun Chen. 2024. Making large language models perform better in knowledge graph completion. In Proceedings of the 32nd ACM International Conference on Multimedia, pages 233242.

Lianhe Zhao, Xiaoning Qi, Yang Chen, Yixuan Qiao, Dechao Bu, Yang Wu, Yufan Luo, Sheng Wang, Rui Zhang, and Yi Zhao. 2023. Biological knowledge graph-guided investigation of immune therapy response in cancer with graph neural network. Briefings in Bioinformatics, 24(2):bbad023.

Shuangjia Zheng, Jiahua Rao, Ying Song, Jixian Zhang, Xianglu Xiao, Evandro Fei Fang, Yuedong Yang, and Zhangming Niu. 2021. Pharmkg: a dedicated knowledge graph benchmark for bomedical data mining. Briefings in bioinformatics, 22(4):bbaa344.

Marinka Zitnik, Monica Agrawal, and Jure Leskovec. 2018. Modeling polypharmacy side effects with graph convolutional networks. Bioinformatics, 34(13):i457i466.

Xiangsheng Zuo, Weiguo Xu, Min Xu, Rui Tian, Micheline J Moussalli, Fei Mao, Xiaofeng Zheng, Jing Wang, Jeffrey S Morris, Mihai Gagea, et al. 2017. Metastasis regulation by ppard expression in cancer cells. JCI insight, 2(1).

# A Appendix

# A.1 Details of the Dataset

Table 4 presents the statistical details of the four datasets used in our study.

Table 4: Statistics of the four datasets.   

<table><tr><td>Datasets</td><td>Entities</td><td>Relations</td><td>Training</td><td>Validation</td><td>Testing</td></tr><tr><td>WN18RR</td><td>40,943</td><td>11</td><td>86,835</td><td>3,034</td><td>3,134</td></tr><tr><td>FB15K-237</td><td>14,541</td><td>237</td><td>272,115</td><td>17,535</td><td>20,466</td></tr><tr><td>PharmKG</td><td>7,601</td><td>28</td><td>400,788</td><td>49,536</td><td>50,036</td></tr><tr><td>PrimeKG</td><td>26,509</td><td>4</td><td>130,535</td><td>500</td><td>500</td></tr></table>

WN18RR (MIT License), derived from WordNet (Miller, 1995), contains word sense entities and lexical-semantic relations like hypernymy. FB15k-237 (CC BY 4.0), from Freebase (Bollacker et al., 2008), consists of entities such as people and organizations with factual relations like affiliation and location. PharmKG (Apache-2.0) focuse on pharmaceutical data, capturing information about genes, diseases, chemicals. PrimeKG (CC0 1.0) is a multimodal BKG that unifies other biological entities like phenotypes and pathways for precision medicine analysis.

For WN18RR and FB15k-237, we adopted the node and relation texts provided by KG-BERT (Yao et al., 2019). For PharmKG, we utilized the PharmKG-8k version from the original work (Zheng et al., 2021),which filtered high-quality entities based on criteria such as FDA approval and MeSH tree classification and provided a partitioned dataset.

The PrimeKG dataset used in our study is a subset extracted from the original PrimeKG (Chandak et al., 2023) tailored for drug repurposing task. Specifically, we first selected triples from PrimeKG that have a head node of type "drug", a tail node of type "disease", and a relation of "indication". There are 9,388 such triples in total. Next, we randomly split them into 8,388 triples for training, 500 for validation, and 500 for testing, ensuring that the entities in the validation and test sets are also present in the training set. Finally, we enriched the training set by adding additional triples with the following (head, relation, tail) patterns: (drug, target, gene/protein), (gene/protein, associated with, disease), and (gene/protein, ppi, gene/protein). First, we added triples linking the existing drug and disease entities to gene/protein entities; then, we added triples connecting gene/protein entities to one another. In addition, to simplify the problem, we imposed an upper limit on the degree of gene/protein entities to mitigate the influence of hub nodes.

# A.2 Prompt Template

As shown in Table 5, for both the general KG (WN18RR and FB15k-237) and the biomedical KG (PharmKG and PrimeKG), the prompt template remains consistent generally, comprising a simple instruction, a candidates set, corresponding structural embeddings (initially represented by [Placeholder]) for reference, and a question. The only difference is the role name assigned to the LLM (either linguist or biomedical scientist).

Table 5: Prompt template for DrKGC   

<table><tr><td>You are an excellent {linguist, biomedical scientist}. The task is to predict the answer based on the given question, and you only need to answer one entity. The answer must be in (&#x27;candidatel&#x27;, &#x27;candidate2&#x27;, &#x27;candidate3&#x27;, &#x27;candidate4&#x27;, &#x27;candidate5&#x27;, &#x27;candidate6&#x27;, &#x27;candidate7&#x27;, &#x27;candidate8&#x27;, &#x27;candidate9&#x27;, &#x27;candidate10&#x27;, &#x27;candidate11&#x27;, &#x27;candidate12&#x27;, &#x27;candidate13&#x27;, &#x27;candidate14&#x27;, &#x27;candidate15&#x27;, &#x27;candidate16&#x27;, &#x27;candidate17&#x27;, &#x27;candidate18&#x27;, &#x27;candidate19&#x27;, &#x27;candidate20&#x27;). You can refer to the entity embeddings: &#x27;query entity&#x27;: [Placeholder], &#x27;candidate1&#x27;: [Placeholder], &#x27;candidate2&#x27;: [Placeholder], &#x27;candidate3&#x27;: [Placeholder], &#x27;candidate4&#x27;: [Placeholder], &#x27;candidate5&#x27;: [Placeholder], &#x27;candidate6&#x27;: [Placeholder], &#x27;candidate7&#x27;: [Placeholder], &#x27;candidate8&#x27;: [Placeholder], &#x27;candidate9&#x27;: [Placeholder], &#x27;candidate10&#x27;: [Placeholder], &#x27;candidate11&#x27;: [Placeholder], &#x27;candidate12&#x27;: [Placeholder], &#x27;candidate13&#x27;: [Placeholder], &#x27;candidate14&#x27;: [Placeholder],</td></tr></table>

# A.3 Question-Template Lexicon

For each of the four datasets, two question-template lexicons are provided. One lexicon is designed to use the head node and relation to predict the tail node (corresponding to the tail prediction task), while the other is designed to use the tail node and relation to query the head node (corresponding to the head prediction task). In practice, the appropriate lexicon is selected based on the dataset and the prediction task (head or tail). For each incomplete triple, the corresponding question template is retrieved using the query relation, and then the query entity is inserted into the "{ }" placeholder, generating the final question. Tables 6 and 7 illustrate the two question-template lexicons for WN18RR as examples.

# tail_prediction:   
"also see":   
"What is additionally relevant or similar to   
{}?,"   
"derivationally related form":   
"What is a word or concept that is derivationally   
related to {}?,"   
"has part":   
"What part does {} have?,"   
"hypernym":   
"What is a more general category or class that   
includes {}?,"   
"instance hypernym":   
"Of what category or class is {} a specific   
instance?,"   
"member meronym":   
"What is included as a member of {}?,"   
"member of domain region":   
"What is associated with {} in terms of regional   
terms or concepts?,"   
"member of domain usage":   
"What is associated with {} in terms of specific   
usage or context?,"   
"similar to":   
"What is similar to {}?,"   
"synset domain topic of":   
"What topic or field is {} associated with?,"   
"verb group":   
"What verb is in the same semantic or functional   
group as {}?"

# A.4 Rule Mining and Subgraph Retrieval Strategy

# head_prediction:   
"also see":   
"What is related or similar to {}?,"   
"derivationally related form":   
"What word or concept leads to {}?,"   
"has part":   
"What includes {} as a part?,"   
"hypernym":   
"What is a example or specific instance of {}?,"   
"instance hypernym":   
"What entity is classified under {}?,"   
"member meronym":   
"What larger group does $\{ \}$ belong to?,"   
"member of domain region":   
"What is associated with the region of {}?,"   
"member of domain usage":   
"What is used in the same context as {}?,"   
"similar to":   
"What is considered similar to {}?,"   
"synset domain topic of":   
"What is associated with the field or topic of   
{}?,"   
"verb group":   
"What other verb is in the same functional or   
semantic group as {}?"

Table 6: Tail prediction question-template lexicon for WN18RR.   
Table 7: Head prediction question-template lexicon for WN18RR.   
Table 8: Performance of DrKGC with RNNLogic and random rules $\Delta \%$ values indicate differences from using NCRL).   

<table><tr><td rowspan="2">Dataset</td><td colspan="2">RNNLogic</td><td colspan="2">Random Rules</td></tr><tr><td>MRR (∆%)</td><td>Hits@1 (∆%)</td><td>MRR (∆%)</td><td>Hits@1 (∆%)</td></tr><tr><td>WN18RR</td><td>0.706 (-1.40)</td><td>0.640 (−2.14)</td><td>0.682 (−4.75)</td><td>0.609 (−6.88)</td></tr><tr><td>FB15K-237</td><td>0.455 (-3.60)</td><td>0.384 (-5.42)</td><td>0.446 (-5.51)</td><td>0.376 (7.39)</td></tr><tr><td>PharmKG</td><td>0.265 (-0.36)</td><td>0.182 (-0.55)</td><td>0.262 (-1.50)</td><td>0.180 (−1.63)</td></tr><tr><td>PrimeKG</td><td>0.652 (-0.91)</td><td>0.588 (−0.68)</td><td>0.637 (-3.19)</td><td>0.569 (-3.89)</td></tr></table>

We first employ the lightweight NCRL model to mine logical rules from the knowledge graph. To further justify the use of NCRL, we evaluate DrKGC by replacing NCRL with RNNLogic and with randomly generated rules. The comparison results are presented in Table 8.

The results show that using rules mined by RNN-Logic causes a slight decrease in DrKGC's performance, demonstrating that the choice of rule mining model can influence overall effectiveness. Employing randomly generated rules leads to a more pronounced degradation and falls behind both the NCRL and RNNLogic, which further validates the appropriateness of NCRL as our rule miner.

To further ensure the quality and reliability of the automatically learned rules, we apply a twostage post-processing pipeline comprising conflict resolution and redundancy elimination. First, for conflict resolution, we group rules by identical bodies and, when a group yields more than one distinct head, which indicates potential conflict, we retain only the rule with the highest confidence score. Next, to eliminate redundancy, we examine pairs of rules that share the same head: if the body of rule A is a strict subset of the body of rule B and A's confidence exceeds B's, we remove B as redundant.

During subgraph retrieval, we constrain the subgraph size by the hyperparameter $\tau$ ,which limits the number of triples and is set to 100 after comparing the DrKGC performance of taking $\{ 5 0 , 1 0 0 , 2 0 0 \}$ , and control its depth by the length of the rule. The maximum rule length is defined during the training of the logical rule learning model; we set this to 3 to match the configuration of the original NCRL work.

# A.5 Model Training

Inspired by previous work (Wei et al., 2023; Liu et al., 2024), our model training does not strictly follow the traditional paradigm of using fixed training, validation, and test sets. Specifically, we first use the KG dataset's standard splits for training, validation, and testing to train a lightweight model. We then employ this trained lightweight model to perform head and tail predictions on every triple in the validation set, generating candidate rankings that are used to construct prompts. In the LLM fine-tuning phase, we re-partition the validation set (Liu et al., 2024) and utilize it to fine-tune the LLM. Finally, model performance is evaluated on the test set in the usual manner. For each triple in the test set, both head and tail predictions are conducted to ensure fairness. This approach not only reduces the volume of training data required for fine-tuning but also avoids the issue where the trained lightweight model consistently ranks the correct answer for incomplete triples in the training set first, which could mislead the LLM selection.

In lightweight models training phase, for WN18RR, FB15k-237, and PharmKG, we use the hyperparameters consistent with the original publications of their corresponding methods. For PrimeKG, the optimal parameters identified via grid search are provided in Table 9. In the LLM fine-tuning phase, we adjust the learning rate $\{ 2 \times 1 0 ^ { - 3 } , 2 \times 1 0 ^ { - 4 } \}$ , the number of GCN layers $\{ 1 , 2 \}$ and the size of GCN hidden dimension $\{ 1 2 8 , 2 5 6 \}$ , and set the epoch size to 15 with early stopping. The time required for LLM fine-tuning is detailed in Table 10.

Table 9: Optimal hyperparameters for lightweight model on PrimeKG.   

<table><tr><td></td><td>TransE</td><td>RotatE</td><td>DistMult</td><td>ComplEx</td><td>R-GCN</td><td>HRGAT</td></tr><tr><td>Batch Size</td><td>512</td><td>512</td><td>512</td><td>512</td><td>256</td><td>128</td></tr><tr><td>Learning Rate</td><td>2e-3</td><td>1e-4</td><td>1e-4</td><td>2e-3</td><td>1e-3</td><td>1e-3</td></tr><tr><td>Negative Sampling</td><td>512</td><td>512</td><td>512</td><td>512</td><td>512</td><td>40</td></tr><tr><td>Hidden Dimension</td><td>1000</td><td>2000</td><td>2000</td><td>1000</td><td>200</td><td>200</td></tr></table>

Table 10: LLM fine-tuning time statistics.   

<table><tr><td></td><td>WN18RR</td><td>FB15k-237</td><td>PharmKG</td><td>PrimeKG</td></tr><tr><td>Runtime</td><td>3:01:31</td><td>8:21:16</td><td>2:22:27</td><td>37:09</td></tr></table>

# A.6 Impact of LLM Size and Generation

In this section, we first evaluate the impact of the LLM's size by comparing Llama-3-8B with a smaller variant, Llama-3.2-3B. The comparison results are presented in Table 11. Overall, the performance achieved with the Llama-3.2-3B LLM is inferior compared to that of the Llama-3-8B, which is consistent with our expectations. This difference arises from the reduced number of parameters in

the smaller model, inherently limiting its expressive power and reasoning capabilities.   

<table><tr><td>Dataset</td><td>MRR (∆)</td><td>Hits@1 (∆)</td><td>Hits@3 (∆)</td><td>Hits@10 (∆)</td></tr><tr><td>WN18RR</td><td>0.709 (-0.07)</td><td>0.644 (-0.10)</td><td>0.754 (-0.03)</td><td>0.811 (-0.02)</td></tr><tr><td>FB15k237</td><td>0.466 (-0.06)</td><td>0.397 (-0.09)</td><td>0.494 (-0.04)</td><td>0.596 (-0.03)</td></tr><tr><td>PharmKG</td><td>0.260 (-0.06)</td><td>0.172 (-0.11)</td><td>0.292 (-0.01)</td><td>0.436 (-0.00)</td></tr><tr><td>PrimeKG</td><td>0.656 (-0.02)</td><td>0.595 (+0.03)</td><td>0.691 (-0.14)</td><td>0.762 (-0.08)</td></tr></table>

Table 11: DrKGC Performance with Llama-3.2-3B (∆ values indicate differences from Llama-3-8B).

We also compared with Llama-2-7B, an earlier generation model of similar size. Table 12 shows the comparison results relative to Llama-3-8B.

Table 12: DrKGC Performance with Llama-2-7B (∆ values indicate differences from Llama-3-8B).   

<table><tr><td>Dataset</td><td>MRR (∆)</td><td>Hits@1 (∆)</td><td>Hits@3 (∆)</td><td>Hits@10 (∆)</td></tr><tr><td>WN18RR</td><td>0.706 (-0.10)</td><td>0.642 (-0.12)</td><td>0.749 (-0.08)</td><td>0.812 (-0.01)</td></tr><tr><td>FB15k237</td><td>0.464 (-0.08)</td><td>0.396 (-0.10)</td><td>0.494 (-0.04)</td><td>0.597 (-0.02)</td></tr><tr><td>PharmKG</td><td>0.262 (-0.04)</td><td>0.177 (-0.06)</td><td>0.290 (-0.03)</td><td>0.436 (-0.00)</td></tr><tr><td>PrimeKG</td><td>0.652 (-0.06)</td><td>0.587 (-0.05)</td><td>0.698 (-0.07)</td><td>0.765 (-0.05)</td></tr></table>
