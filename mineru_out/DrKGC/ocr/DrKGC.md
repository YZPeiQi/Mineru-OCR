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

![](images/c292d3a1e28f18704755ace1c2d9446449acac81ca9566ddc9ad3b0cd5c48d97.jpg)  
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

![](images/3139b389261be75938ecfe323204a2845d944693a657e48bc40178eea54c722a.jpg)  
Figure 2: Robustness evaluation on WN18RR. (a) Comparison of evaluation metrics under the inductive setting versus the overall test set. (b) Impact of proportional noise addition on model performance.

![](images/a3332e3786118c5ab06724ce3d33170bbeb80a5416a40af3e646806f115b4ba2.jpg)  
Figure 3: Impact of $\tau$ on DrKGC Performance and time consumption on WN18RR.

# 4.6 Analysis of LLM Selection

In this section, we further investigate the impact of employing other different LLMs within DrKGC on prediction performance. In addition to Llama-3-8B, we compare Mistral-7B and a biomedicalfocused instruction-tuning variant, MedLlama-3- 8B. The results of replacing the LLM component in DrKGC are presented in Figure 4. Overall, Llama-3-8B delivers the best performance, while Mistral-7B underperforms, despite achieving the highest Hits $@ 1 0$ on FB15k-237. Notably, MedLlama-3-8B performs slightly worse than Llama-3-8B even on two BKGs, only outperforming in Hits $@ 1$ on PharmKG. This suggests that domain-specific

LLMs like MedLlama-3, though enriched with biomedical knowledge, may not generalize well to structured relational reasoning tasks such as KGC. MedLlama-3 is primarily optimized for biomedical question answering and clinical text generation, rather than for link prediction or graph-based inference, which limits its effectiveness in this setting. This also demonstrates the benefit of DrKGC's structure-aware design.

![](images/9ce74184b73a5c06e98c8761276fffc5078f4a0d9da94be767d55cc56fd28a6f.jpg)  
Figure 4: Comparison of DrKGC performance using different LLMs across four datasets.

# 4.7 Case Study

To illustrate the practical utility of our approach, we conducted a drug repurposing case study for "breast cancer" using the PrimeKG dataset. In this study, we defined "Breast Cancer" as the query entity and "indication" as the query relation for head prediction. Recognizing that multiple drugs may be effective in treating breast cancer, we employed DrKGC to generate the top 10 predictions. This process was executed iteratively.

To validate our results, we conducted a manual evaluation by clinical trials and published literature (Zheng et al., 2021; Xiao et al., 2024). Specifically, if a predicted drug is documented on ClinicalTrials.gov, we record the corresponding NCT ID as evidence. If not, we search PubMed for supporting literature and record the corresponding PMID. In the absence of evidence from either source, "No evidence found" is recorded.

Table 3 shows the drug repurposing prediction results. Figure 5 illustrates a portion of the retrieved subgraph from the first prediction iteration, where three drugs—Troglitazone, Rosiglitazone, and Cardarine—share mechanism paths that are multi-hop connected to the breast cancer entity. Consider the paths "Troglitazone—PPARDbreast cancer" and "TroglitazonePPARDHDAC7breast cancer": Troglitazone targets PPARD, a druggable protein and a key molecular target in metastatic cancer (Zuo et al., 2017), and PPARD also interacts with HDAC7, which regulates genes critical for tumor growth and the maintenance of cancer stem cells (Caslini et al., 2019). This mechanistic insight provided by DrKGC's subgraph both supports and explains its biomedical predictions.

Table 3: Top 10 predicted drugs for Breast Cancer.   

<table><tr><td></td><td>Predicted Drugs</td><td>Evidence Source</td><td>PMID or NCT ID</td></tr><tr><td>1</td><td>Enzalutamide</td><td>Clinical Trial</td><td>NCT02750358</td></tr><tr><td>2</td><td>Troglitazone</td><td>Literature</td><td>31894283</td></tr><tr><td>3</td><td>Rosiglitazone</td><td>Clinical Trial</td><td>NCT00933309</td></tr><tr><td>4</td><td>Dichloroacetic Acid</td><td>Clinical Trial</td><td>NCT01029925</td></tr><tr><td>5</td><td>GTI 2040</td><td>Clinical Trial</td><td>NCT00068588</td></tr><tr><td>6</td><td>Uridine Monophosphate</td><td>Literature</td><td>32382150</td></tr><tr><td>7</td><td>Nimesulide</td><td>Clinical Trial</td><td>NCT01500577</td></tr><tr><td>8</td><td>Cardarine</td><td>Literature</td><td>15126355</td></tr><tr><td>9</td><td>Drospirenone</td><td>Clinical Trial</td><td>NCT00676065</td></tr><tr><td>10</td><td>Vitamin A</td><td>Literature</td><td>34579037</td></tr></table>

![](images/4b0fba842ce50b8c489dd3cfc5e31eaaee3a0405cee3bd38624b1101b3b9b0d0.jpg)  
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