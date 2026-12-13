## Abstract
In this paper, we present a new embedding model, called M3-Embedding , which is distinguished for its versatility in Multi-Linguality , Multi-Functionality , and Multi-Granularity . It can support more than 100 working languages, leading to new state-of-the-art performances on multi-lingual and cross-lingual retrieval tasks. It can simultaneously perform the three common retrieval functionalities of embedding model: dense retrieval, multi-vector retrieval, and sparse retrieval, which provides a unified model foundation for real-world IR applications. It is able to process inputs of different granularities, spanning from short sentences to long documents of up to 8192 tokens. The effective training of M3-Embedding involves the following technical contributions. We propose a novel self-knowledge distillation approach, where the relevance scores from different retrieval functionalities can be integrated as the teacher signal to enhance the training quality. We also optimize the batching strategy, enabling a large batch size and high training throughput to ensure the discriminativeness of embeddings. To the best of our knowledge, M3-Embedding is the first embedding model which realizes such a strong versatility. The model and code will be publicly available at https://github.com/FlagOpen/FlagEmbedding.

## 1 Introduction

Embedding models are a critical form of DNN application in natural language processing. They encode the textual data in the latent space, where the underlying semantics of the data can be expressed by the output embeddings . With the advent of pre-trained language models, the quality of text embeddings have been substantially improved, making them imperative components for information retrieval (IR). One common form of embedding-based IR is dense retrieval, where relevant answers to the query can be retrieved based on the embedding similarity . Besides, the embedding model can also be applied to other IR tasks, such as multi-vector retrieval where the fine-grained relevance between query and document is computed based on the interaction score of multiple embeddings , and sparse or lexical retrieval where the importance of each term is estimated by its output embedding .

Despite the widespread popularity of text embeddings, the existing methods are still limited in versatility. First of all, most of the embedding models are tailored only for English, leaving few viable options for the other languages. Secondly, the existing embedding models are usually trained for one single retrieval functionality. However, typical IR systems call for the compound workflow of multiple retrieval methods. Thirdly,
it is challenging to train a competitive long-document retriever due to the overwhelming training cost, where most of the embedding models can only support short inputs.

To address the above challenges, we introduce M3-Embedding , which is pronounced for its breakthrough of versatility in working languages , retrieval functionalities , and input granularities . Particularly, M3-Embedding is proficient in multi-linguality, which is able to support more than 100 world languages. By learning a common semantic space for different languages, enables both multi-lingual retrieval within each language and cross-lingual retrieval between different languages. Besides, it is able to generate versatile embeddings to support different retrieval functionalities, not just dense retrieval, but also sparse retrieval and multi-vector retrieval. Finally, M3-Embedding is learned to process different input granularities, spanning from short inputs like sentences and passages, to long documents of up to 8,192 input tokens.

The effective training of such a versatile embedding model poses a significant challenge. In our work, the following technical contributions are made to optimize the training quality. Firstly, we propose a novel self-knowledge distillatio n framework, where the multiple retrieval functionalities can be jointly learned and mutually reinforced. In M3-Embedding, the [CLS] embedding is used for dense retrieval, while embeddings from other tokens are used for sparse retrieval and multi-vector retrieval. Based on the principle of ensemble learning , such heterogenous predictors can be combined as a stronger predictor. Thus, we integrate the relevance scores from different retrieval functions as the teacher signal, which is used to enhance the learning process via knowledge distillation. Secondly, we optimize the batching strategy to achieve a large batch size and high training throughput, which substantially contributes to the discriminativeness of embeddings. Last but not least, we perform comprehensive and high-quality data curation . Our dataset consists of three sources: 1) the extraction of unsupervised data from massive multi-lingual corpora, 2) the integration of closely related supervised data, 3) the synthesization of scarce training data. The three sources of data are complement to each other and applied to different stages of the training process, which lays foundation for the versatile text embeddings.

M3-Embedding exhibits remarkable versatility in our experiments. It achieves superior retrieval quality for a variety of languages, leading to state-of-the-art performances on popular multi-lingual and cross-lingual benchmarks like MIRACL and MKQA . It effectively learns the three retrieval functionalities, which can not only work individually but also work together for an even stronger retrieval quality. It also well preserves its superior capability across different input granularities within 8192 tokens, which outperforms the existing methods by a notable advantage.

Our work makes the following contributions. 1) We present M3-Embedding, which is the first model which supports multi-linguality, multi-functionality, and multi-granularity. 2) We propose a novel training framework of self-knowledge distillation and efficient batching strategy. And we also perform high-quality curation of training data. 3) Our model, code, and data will all be publicly available, which provides critical resources for both direct usage and future development of text embeddings.

## 2 Related Work

The related works are reviewed from three aspects: general text embeddings, embedding models for neural retrieval, embeddings of multi-linguality.

In the past few years, substantial progress has been achieved in the field of text embedding. One major driving force is the popularity of pre-trained language models, where the underlying semantic of the data can be effectively encoded by such powerful text encoders . In addition, the progress of contrastive learning is another critical factor, especially the improvement of negative sampling and the exploitation of knowledge distillation . On top of these well-established techniques, it becomes increasingly popular to learn versatile embedding models, which are able to uniformly support a variety of application scenarios. So far, there have been many impactful methods in the direction, like Contriever , LLM-Embedder , E5 , BGE , SGPT , and Open Text Embedding , which significantly advance the usage of text embeddings for general tasks.

One major application of embedding models is neural retrieval . By measuring the semantic relationship with the text embeddings, the relevant answers to the input query can be retrieved based on the embedding similarity. The most common form of embedding-based retrieval method is dense retrieval , where the text encoder’s outputs are aggregated (e.g., via [CLS] or mean-pooling) to compute the embedding similarity. Another common alternative is known as multi-vecor retrieval , which applies fine-grained interactions for the text encoder’s outputs to compute the embedding similarity. Finally, the text embeddings can also be transformed into term weights, which facilitates sparse or lexical retrieval . Typically, the above retrieval methods are realized by different embedding models. To the best of our knowledge, no existing method is able to unify all these functionalities.

Despite the substantial technical advancement, most of the existing text embeddings are developed only for English, where other languages are lagging behind. To mitigate this problem, continual efforts are presented from multiple directions. One is the development of pre-trained multi-lingual text encoders, such as mBERT , mT5 , XLM-R . Another one is the curation of training and evaluation data for multi-lingual text embeddings, e.g., MIRACL , mMARCO , Mr. TyDi , MKQA . At the same time, the multi-lingual text embeddings are continually developed from the community, e.g., mDPR , mContriever , mE5 , etc. However, the current progress is still far from enough given the notable gap with English models and the huge imbalance between different languages.

## 3 M3-Embedding

M3-Embedding realizes three-fold versatility. It supports a wide variety of languages and handles input data of different granularities. Besides, it unifies the common retrieval functionalities of text embeddings. Formally, given a query $q$ in an arbitrary language $x$ , it is able to retrieve document $d$ in language $y$ from the corpus $D^{y}$ : $d^{y}\leftarrow\mathrm{fn}^{*}(q^{x},D^{y})$ . In this place, $\mathrm{fn}^{*}(\cdot)$ belongs to any of the functions: dense, sparse/lexical, or multi-vector retrieval; $y$ can be another language or the same language as $x$ .

## 3.1 Data Curation

The training of M3-Embedding calls for a large-scale and diverse multi-lingual dataset.
In this work, we perform comprehensive data collection from three sources: the unsupervised data from unlabeled corpora, the fine-tuning data from labeled corpora, and the fine-tuning data via synthesization (shown as Table 1 ). The three data sources complement to each other, which are applied to different stages of the training process. Particularly, the unsupervised data is curated by extracting the rich-semantic structures, e.g., title-body, title-abstract, instruction-output, etc., within a wide variety of multi-lingual corpora, including Wikipedia, S2ORC , xP3 , mC4 , and CC-News . Besides, the well-curated data from MTP is directly incorporated. To learn the unified embedding space for cross-lingual semantic matching, the parallel sentences are introduced from two translation datasets, NLLB and CCMatrix . The raw data is filtered to remove potential bad contents and low-relevance samples. In total, it brings in 1.2 billion text pairs of 194 languages and 2655 cross-lingual correspondences.

In addition, we collect relatively small but diverse and high-quality fine-tuning data from labeled corpora. For English, we incorporate eight datasets, including HotpotQA , TriviaQA , NQ , MS MARCO , COLIEE , PubMedQA , SQuAD , and NLI data collected by SimCSE . For Chinese, we incorporate seven datasets, including DuReader , mMARCO-ZH , T 2 -Ranking , LawGPT 1 1 1 https://github.com/LiuHC0428/LAW-GPT , CMedQAv2 , NLI-zh 2 2 2 https://huggingface.co/datasets/shibing624/nli-zh-all , and LeCaRDv2 . For other languages, we leverage the training data from Mr. Tydi and MIRACL .

Finally, we generate synthetic data to mitigate the shortage of long document retrieval tasks and introduce extra multi-lingual fine-tuning data (denoted as MultiLongDoc). Specifically, we sample lengthy articles from Wiki and MC4 datasets and randomly choose paragraphs from them. Then we use GPT-3.5 to generate questions based on these paragraphs. The generated question and the sampled article constitute a new text pair to the fine-tuning data. Detailed specifications are presented in Appendix A.2 .

## 3.2 Hybrid Retrieval

M3-Embedding unifies all three common retrieval functionalities of the embedding model, i.e. dense retrieval, lexical (sparse) retrieval, and multi-vector retrieval. The formulations are presented as follows.

$\bullet$ Dense retrieval . The input query $q$ is transformed into the hidden states $\mathbf{H_{q}}$ based on a text encoder. We use the normalized hidden state of the special token “[CLS]” for the representation of the query: $e_{q}=norm(\mathbf{H_{q}}[0])$ . Similarly, we can get the embedding of passage $p$ as $e_{p}=norm(\mathbf{H_{p}}[0])$ . Thus, the relevance score between query and passage is measured by the inner product between the two embeddings $e_{q}$ and $e_{p}$ : $s_{dense}\leftarrow\langle e_{p},e_{q}\rangle$ .

$\bullet$ Lexical Retrieval . The output embeddings are also used to estimate the importance of each term to facilitate lexical retrieval. For each term $t$ within the query (a term is corresponding to a token in our work), the term weight is computed as $w_{q_{t}}\leftarrow\mathsf{Relu}(\mathbf{W}_{lex}^{T}\mathbf{H_{q}}[i]))$ , where $\mathbf{W}_{lex}\in\mathcal{R}^{d\times 1}$ is the matrix mapping the hidden state to a float number. If a term $t$ appears multiple times in the query, we only retain its max weight. We use the same way to compute the weight of each term in the passage. Based on the estimation term weights, the relevance score between query and passage is computed by the joint importance of the co-existed terms (denoted as $q\cap p$ ) within the query and passage: $s_{lex}\leftarrow\sum_{t\in q\cap p}(w_{q_{t}}*w_{p_{t}})$ .

$\bullet$ Multi-Vector Retrieval . As an extension of dense retrieval, the multi-vector method makes use of the entire output embeddings for the representation of query and passage: $E_{q}=norm(\mathbf{W}_{mul}^{T}\mathbf{H_{q}})$ , $E_{p}=norm(\mathbf{W}_{mul}^{T}\mathbf{H_{p}})$ , where $\mathbf{W}_{mul}\in\mathbb{R}^{d\times d}$ is the learnable projection matrix. Following ColBert , we use late-interaction to compute the fine-grained relevance score: $s_{mul}\leftarrow\frac{1}{N}\sum_{i=1}^{N}\max_{j=1}^{M}E_{q}[i]\cdot E_{p}^{T}[j]$ ; $N$ and $M$ are the lengths of query and passage.

Thanks to the multi-functionality of the embedding model, the retrieval process can be conducted in a hybrid process . First of all, the candidate results can be individually retrieved by each of the methods (the multi-vector method can be exempted from this step due to its heavy cost). Then, the final retrieval result is re-ranked based on the integrated relevance score: $s_{rank}\leftarrow s_{dense}+s_{lex}+s_{mul}$ .

## 3.3 Self-Knowledge Distillation

The embedding model is trained to discriminate the positive samples from the negative ones. For each of the retrieval methods, it is expected to assign a higher score for the query’s positive samples compared with the negative ones. Therefore, the training process is conducted to minimize the InfoNCE loss, whose general form is presented by the following loss function: $\mathcal{L}=-\log\frac{\exp(s(q,p^{*})/\tau)}{\sum_{p\in\{p^{*},P^{\prime}\}}\exp(s(q,p)/\tau)}.$ (1) Here, $p^{*}$ and $P^{\prime}$ stand for the positive and negative samples to the query $q$ ; $s(\cdot)$ is any of the functions within { $s_{dense}(\cdot)$ , $s_{lex}(\cdot)$ , $s_{mul}(\cdot)$ }.

The training objectives of different retrieval methods can be mutually conflicting with each their. Therefore, the native multi-objective training can be unfavorable to the embedding’s quality. To facilitate the optimization of multiple retrieval functions, we propose to unify the training process on top of self-knowledge distillation . Particularly, based on the principle of ensemble learning , the predictions from different retrieval methods can be integrated as a more accurate relevance score given their heterogeneous nature. In the simplest form, the integration can just be the sum-up of different prediction scores: $s_{inter}\leftarrow s_{dense}+s_{lex}+s_{mul}.$ (2) In previous studies, the training quality of embedding model can benefit from knowledge distillation, which takes advantage of fine-grained soft labels from another ranking model . In this place, we simply employ the integration score $s_{inter}$ as the teacher, where the loss function of each retrieval method is modified as: $\mathcal{L}^{\prime}_{*}\leftarrow-p(s_{inter})*\log p(s_{*}).$ (3) Here, $p(\cdot)$ is the softmax activation; $s_{*}$ is any of the members within $s_{dense}$ , $s_{lex}$ , and $s_{mul}$ . We further integrate and normalize the modified loss function: $\mathcal{L}^{\prime}\leftarrow\big(\mathcal{L}^{\prime}_{dense}+\mathcal{L}^{\prime}_{lex}+\mathcal{L}^{\prime}_{mul}\big)/3.$ (4) Finally, we derive the final loss function for self-knowledge distillation with the linear combination of $\mathcal{L}$ and $\mathcal{L}^{\prime}$ : $\mathcal{L}_{final}\leftarrow\mathcal{L}+\mathcal{L}^{\prime}$ .

The overall training process is a multi-stage workflow (Figure 2 ).
We use an XLM-RoBERTa model pre-trained further through the RetroMAE method as the base text encoder.
Firstly, the text encoder is pre-trained with the massive unsupervised data, where only the dense retrieval is trained in the basic form of contrastive learning. The self-knowledge distillation is applied to the second stage, where the embedding model is fine-tuned to establish the three retrieval functionalities. Both labeled and synthetic data are used in this stage, where hard negative samples are introduced for each query following the ANCE method .
Detailed processing is presented in Appendix B.1 .

## 3.4 Efficient Batching

The embedding model needs to learn from diverse and massive multi-lingual data to fully capture the general semantic of different languages. It also needs to keep the batch size as large as possible (where a huge amount of in-batch negatives can be leveraged) so as to ensure the discriminativeness of text embeddings. Given the limitations on GPU’s memory and computation power, people usually truncate the input data into short sequences for high throughput of training and a large batch size.
However, the common practice is not a feasible option for M3-Embedding because it needs to learn from both short and long-sequence data to effectively handle the input of different granularities. In our work, we improve the training efficiency by optimizing the batching strategy, which enables high training throughput and large batch sizes.

Particularly, the training data is pre-processed by being grouped by sequence length. When producing a mini-batch, the training instances are sampled from the same group. Due to the similar sequence lengths, it significantly reduces sequence padding (marked in red) and facilitates a more effective utilization of GPUs.
Besides, when sampling the training data for different GPUs, the random seed is always fixed, which ensures the load balance and minimizes the waiting time in each training step.
Besides, when handling long-sequence training data, the mini-batch is further divided into sub-batches, which takes less memory footprint. We iteratively encode each sub-batch using gradient checkpointing and gather all generated embeddings.
This method can significantly increase the batch size. For example, when processing text with a length of 8192, the batch size can be increased by more than 20 times. For more details please refer to Appendx B.3 .
Finally, the embeddings from different GPUs are broadcasted, allowing each device to obtain all embeddings in the distributed environment, which notably expands the scale of in-bath negative samples.

However, users may lack sufficient computational resources or data to train a long-text model.
Therefore, we also propose an MCLS strategy to enhance the model’s long-text capabilities without the need for training. This strategy leverages multiple CLS tokens to capture text semantics, applied during inference. Refer to Appendix B.2 for more details.

## 4 Experiment

In the following part, we evaluate our model on three tasks: multi-lingual retrieval, cross-lingual retrieval, and long-doc retrieval.

## 4.1 Multi-Lingual Retrieval

We evaluate the multi-lingual retrieval performance with MIRACL , which consists of ad-hoc retrieval tasks in 18 languages. Each task is made up of query and passage presented in the same language. Following the official benchmark, we evaluate our method using Pyserini , and use nDCG@10 as the primary evaluation metric (Recall@100 is also measured and reported in Appendix C ). We incorporate the following baselines in our experiment: the lexical retrieval method: BM25 ; the dense retrieval methods: mDPR 3 3 3 https://huggingface.co/castorini/mdpr-tied-pft-msmarco , mContriever 4 4 4 https://huggingface.co/facebook/mcontriever-msmarco , mE5 ${}_{\mathrm{\text{large}}}$ and E5 ${}_{\mathrm{\text{mistral-7b}}}$ .
To make the BM25 and M3 more comparable, in the experiment, we use the same tokenizer as M3 (i.e., the tokenizer of XLM-Roberta) for BM25.
Using the same vocabulary from XLM-Roberta can also ensure that both approaches have the same retrieval latency.
We also make a comparison with Text-Embedding-3-Large(abbreviated as OpenAI-3), which was recently released by OpenAI 5 5 5 https://platform.openai.com/docs/guides/embeddings .

We can make the following observations according to the experiment result in Table 2 . Firstly, M3-Embedding already achieves a superior retrieval performance with only its dense retrieval functionality (denoted as Dense ). It not only outperforms other baseline methods in the average performance, but also maintains a consistent empirical advantage in most of individual languages. Even compared with E5 ${}_{\mathrm{\text{mistral-7b}}}$ , which leverages a much larger Mistral-7B model as the text encoder and specifically trained with English data, our method is able to produce a similar result in English and notably higher results in the other languages. Besides, the sparse retrieval functionality (denoted as Sparse ) is also effectively trained by M3-Embedding, as it outperforms the typical BM25 methods in all languages. We can also observe the additional improvement from multi-vector retrieval 6 6 6 Mult-vec is used to re-rank the top-200 candidates from Dense for efficient processing. (denoted as Mult-vec ), which relies on fine-grained interactions between query and passage’s embeddings to compute the relevance score. Finally, the collaboration of dense and sparse method, e.g., Dense+Sparse 7 7 7 Retrieve the top-1000 candidates with dense and sparse method; then re-rank using the sum of two scores. , leads to a further improvement over each individual method; and the collaboration of all three methods 8 8 8 Re-rank based on the sum of all three scores. (denoted as All ) brings forth the best performance.

## 4.2 Cross-Lingual Retrieval

We make evaluation for the cross-lingual retrieval performance with the MKQA benchmark , which includes queries in 25 non-English languages. For each query, it needs to retrieve the ground-truth passage from the English Wikipedia corpus. In our experiment, we make use of the well-processed corpus offered by the BEIR 9 9 9 https://huggingface.co/datasets/BeIR/nq . Following the previous study , we report Recall@100 as the primary metric (Recall@20 is reported as an auxiliary metric in the Appendix).

The experiment result is shown in Table 3 . Similar to our observation in multi-lingual retrieval, M3-Embedding continues to produce a superior performance, where it notably outperforms other baseline methods purely with its dense retrieval functionality (Dense). The collaboration of different retrieval methods brings in further improvements, leading to the best empirical performance of cross-lingual retrieval. Besides, we can also observe the following interesting results which are unique to this benchmark. Firstly, the performance gaps are not as significant as MIRACL, where competitive baselines like E5 ${}_{\mathrm{\text{mistral-7b}}}$ is able to produce similar or even better results on some of the testing languages. However, the baselines are prone to bad performances in many other languages, especially the low-resource languages, such as ar, km, he, etc. In contrast, M3-Embedding maintains relatively stable performances in all languages, which can largely be attributed to its pre-training over comprehensive unsupervised data. Secondly, although M3-Embedding (Sparse) is still better than BM25, it performs badly compared with other methods. This is because there are only very limited co-existed terms for cross-lingual retrieval as the query and passage are presented in different languages.

## 4.3 Multilingual Long-Doc Retrieval

We evaluate the retrieval performance with longer sequences with two benchmarks: MLDR (Multilingual Long-Doc Retrieval), which is curated by the multilingual articles from Wikipedia, Wudao and mC4 (see Table 8 ), and NarrativeQA 10 10 10 Using the evaluation pipeline from , which is only for English. In addition to the previous baselines, we further introduce JinaEmbeddingv2 11 11 11 https://huggingface.co/jinaai/jina-embeddings-v2-base-en , text-embedding-ada-002 and text-embedding-3-large from OpenAI given their outstanding long-doc retrieval capability.

The evaluation result on MLDR is presented in Table 4 .
Interestingly, M3 (Sparse) turns out to be a more effective method for long document retrieval, which achieves another about 10 points improvement over the dense method. Besides, the multi-vector retrieval is also impressive, which brings 5.1+ points improvement over M3 (Dense). Finally, the combination of different retrieval methods leads to a remarkable average performance of 65.0.

To explore the reason for M3-Embedding’s competitiveness in long-document retrieval, we perform the ablation study by removing the long document data from the fine-tuning stage (denoted as w.o. long). After this modification, the dense method, i.e. Dense-w.o.long, can still outperform the majority of baselines, which indicates that its empirical advantage has been well established during the pre-training stage. We also propose a simple strategy, MCLS, to address this situation (no data or no GPU resource for document-retrieval fine-tuning). Experimental results indicate that MCLS can significantly improve the performance of document retrieval without training ( $41.2\to 45.0$ ).

We make further analysis with NarrativeQA (Table 5 ), where we have similar observations as MLDR. Besides, with the growing of sequence length, our method gradually expands its advantage over baseline (Figure 4 ), which reflects its proficiency in handling long inputs.

## 4.4 Ablation study

Self-knowledge distillation This ablation study is performed to analyze the impact of self-knowledge distillation (skd). Particularly, we disable the distillation processing and have each retrieval method trained independently (denoted as M3-w.o.skd). According to our evaluation on MIRACL (Table 6 ), the original method, i.e. M3 w.skd, brings in better performances than the ablation method in all settings, i.e., Dense, Sparse, Multi-vec. Notably, the impact is more pronounced for sparse retrieval, which indicates the incompatibility between dense and sparse retrieval methods.

Impact of multi-stage training We also conducted experiments to explore the impact of different stages. Fine-tuning indicates fine-tuning directly from the xlm-roberta model, and RetroMAE+Fine-tuning refers to fine-tuning on a model trained with RetroMAE . Meanwhile, RetroMAE+Unsup+Fine-tuning involves fine-tuning on a model trained with RetroMAE and then pre-trained on unsupervised data.
The results are summarized in Table 7 .
We can see that RetroMAE can significantly improve retrieval performance, and pre-training on unsupervised data can further enhance the retrieval ability of the embedding model.

## 5 Conclusion

In this paper, we present M3-Embedding, which achieves notable versatility in supporting multi-lingual retrieval, handling input of diverse granularities, and unifying different retrieval functionalities. We perform comprehensive and high-quality curation of training data, optimize the learning process with self-knowledge distillation, and improve the training through and batch size with efficient batching. The effectiveness of M3-Embedding is verified by our experimental studies, where it leads to superior performances on multi-lingual retrieval, cross-lingual retrieval, and multi-lingual long-document retrieval tasks.

## Appendix A Details of Datasets

## A.1 Collected Data

The language and length distribution (the number of tokens) of the unsupervised data are illustrated in Figure 5 .

We observed that for long texts (e.g., the news in cc-news), the initial sentences tend to be summarizing statements, and the model can rely solely on the information presented in these initial sentences to establish relevant relationships. To prevent the model from focusing solely on these starting sentences, we implemented a strategy of randomly shuffling the order of segments within entire texts. Specifically, we divided the text into three segments, shuffled their order randomly, and recombined them. This approach allows relevant text segments to appear randomly at any position within the long sequence. During training, we applied this operation to passages with a probability of 0.2%.

## A.2 Synthetic Data

The prompt for GPT3.5 is “You are a curious AI assistant, please generate one specific and valuable question based on the following text. The generated question should revolve around the core content of this text, and avoid using pronouns (e.g., ”this”). Note that you should generate only one question, without including additional content:”.
The details of generated dataset are shown in Table 8 .

## Appendix B Implementation Details

## B.1 Experimental Hyperparameters

We adopt a further pre-trained XLM-RoBERTa 12 12 12 https://huggingface.co/FacebookAI/xlm-roberta-large as the foundational model.
We extend the max position to 8192 and update the model via the RetroMAE method.
The data comprises Pile , Wudao , and mC4 datasets. We sampled a total of 184 million text samples from these sources, covering 105 languages.
The maximum sequence length is 8192 and the learning rate is $7\times 10^{-5}$ .
The batch size is set to 32 and we accumulate the gradient over 16 steps.
Pre-training is conducted on 32 A100(40GB) GPUs for 20,000 steps.

For the pre-training with the massive unsupervised data, the max length of query and passage is set to 512 and 8192, respectively. The learning rate is $5\times 10^{-5}$ , the warmup ratio is 0.1 and the weight decay is 0.01. This training process takes 25,000 steps.
For training data with different sequence length ranges (e.g., 0-500, 500-1000, etc.), we use different batch sizes. The details are represented in Table 9 .
The second stage is conducted on 96 A800(80GB) GPUs.

In the fine-tuning stage, we sample 7 negatives for each query.
Refer to Table 9 for the batch size.
In the initial phase, we employed approximately 6000 steps to perform warm-up on dense embedding, sparse embedding and multi-vectors. Subsequently, we conducted unified training with self-knowledge distillation. These experiments were carried out on 24 A800(80GB) GPUs.

## B.2 MCLS Method

The fine-tuning using long text can be constrained
due to the absence of long text data or computation
resources. In this situation, we propose a simple
but effective method: MCLS(Multiple CLS) to enhance the model’s ability without fine-tuning on
long text. The MCLS method aims to utilize multiple CLS tokens to jointly capture the semantics of long texts. Specifically, we insert a CLS token for every fixed number of tokens (in our experiments, we insert a “[CLS]” for each 256 tokens), and each CLS token can capture semantic information from its neighboring tokens. Ultimately, the final text embedding is obtained by averaging the last hidden states of all CLS tokens.

## B.3 Split-batch Method

Algorthm 1 provides the pseudo-code of the split-batch strategy.
For the current batch, we partition it into multiple smaller sub-batches. For each sub-batch we utilize the model to generate embeddings, discarding all intermediate activations via gradient checkpointing during the forward pass. Finally, we gather the encoded results from all sub-batch, and obtain the embeddings for the current batch. It is crucial to enable the gradient-checkpointing strategy; otherwise, the intermediate activations for each sub-batch will continuously accumulate, ultimately occupying the same amount of GPU memory as traditional methods.

In Table 10 , we investigate the impact of split-batch on batch size. It can be observed that, with the split-batch enabled, there is a significant increase in batch size. Simultaneously, the increase becomes more pronounced with longer text lengths, and in the case of a length of 8192, enabling split-batch results in a growth of batch size by over 20 times.

## Appendix C Additional Results

In this section, we present additional evaluation results on the MIRACL and MKQA benchmarks. As shown in Table 11 and 12 , M3-Embedding outperforms all baselines on average.

