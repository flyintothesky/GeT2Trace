"""
CS2Trace
"""
import os
import json
import timeit
import datetime
import numpy as np
import warnings
warnings.filterwarnings('ignore') 
from gensim.models import Doc2Vec
from gensim.models.doc2vec import TaggedDocument
from sklearn.metrics import precision_score, recall_score, f1_score
from gmm_pv import GMM_PV
from gspan_mining.main import main
from gspan_mining.config import parser


"""
 Functions
"""             
# Convert user's minimum support to minsup of gSpan algorithm
def cal_minsup(minsup, graph_num):
    m = minsup * graph_num 
    gspan_minsup = int(m)
    if abs(gspan_minsup - m) >= 0.5:
        gspan_minsup += 1
    if gspan_minsup < 1: 
        gspan_minsup = 1
         
    return str(gspan_minsup)

# Convert dataset of graphs to dataset of subgraphs
def map_subgraph_id(graph_id, fsg_dict):
    subgraph_list = []
    for n in range(1, len(fsg_dict)):
        n = str(n)
        if str(graph_id).strip('\n') in fsg_dict[n]: 
           subgraph_list.append(n)      

    return subgraph_list

# Build graph set                    
def build_graph_set(input_graph_label, output_fsg, output_graph_fsg):
    with open(output_fsg, 'r') as f:
        fsg_dict = dict()
        fsgid_list = []
        gids_list = []
        lines = [line.strip() for line in f.readlines()]
        for i, line in enumerate(lines):
            cols = line.split(' ')       
            if cols[0] == 't':
                fsgid = cols[2]
                fsgid_list.append(str(int(fsgid) + 1))
            elif cols[0] == 'gids':
                gids_sub_list = []
                for i in range(1, len(cols)):              
                    gids_sub_list.append(cols[i].strip(',')) 
                gids_list.append(gids_sub_list) 
        fsg_dict = dict(zip(fsgid_list, gids_list))  

        with open(input_graph_label, 'r') as f_label:           
            for line in f_label:
                label, graph_id = line.split("\t")
                if graph_id != "\n":
                    sub_graphs_id = map_subgraph_id(graph_id, fsg_dict)
                    with open(output_graph_fsg, 'a') as f_fsg:  
                        f_fsg.write("{}\t{}\n".format(label, " ".join(sub_graphs_id)))
    
    return fsg_dict, len(fsgid_list)

# Load terms in the form of their labels
def load_term(file_term):
    labels, terms = [], []
    with open(file_term) as f:
        for line in f:
            label, name, content = line.split("\t")
            if content != "\n":
                labels.append(label)
                terms.append(content.rstrip().split(" "))
    
    return terms, labels 

# Load graphs in the form of FSGs and their labels
def load_graph(file_graph_fsg):
    labels, graphs = [], []
    with open(file_graph_fsg) as f:
        for line in f:
            label, content = line.split("\t")
            if content != "\n":
                labels.append(label)
                graphs.append(content.rstrip().split(" "))
            else:
                labels.append(label)
                graphs.append(graphs[len(graphs)-1])
    
    return graphs, labels 

# Create a graph id for each graph
def assign_graph_id(graphs):
    graphs_with_ids = []
    for idx, val in enumerate(graphs):
        graph_id = "g_{}".format(idx)
        graphs_with_ids.append(TaggedDocument(val, [graph_id]))
        
    return graphs_with_ids

# Calculate the cosine similarity distance between two vectors
def doc_cosine_sim(vecA, vecB):
    csim = np.dot(vecA, vecB) / (np.linalg.norm(vecA) * np.linalg.norm(vecB))
    
    return csim

# Evaluate the performance of model
def evaluate_performance(doc_vec_sim):
    right_num_1 = 0
    wrong_num_1 = 0
    count_1 = 0
    right_num_0 = 0
    wrong_num_0 = 0
    count_0 = 0
    F1_Score = 0.0
    precision = 0.0
    recall = 0.0
    for i in range(link):
        if data_y_sim[i] == 1:
           count_1 += 1
           if doc_vec_sim[i] == data_y_sim[i]:
               right_num_1 += 1
           else:
               wrong_num_1 += 1
        else:
            count_0 += 1
            if doc_vec_sim[i] == data_y_sim[i]:
               right_num_0 += 1
            else:
               wrong_num_0 += 1
    FP = wrong_num_1
    TP = right_num_1
    FN = wrong_num_0
    TN = right_num_0
    try:
        precision = TP / (TP + FP)
        recall = TP / (TP + FN)             
        F1_Score = 2 * precision * recall / (precision + recall)
    except ZeroDivisionError as e:
#         print('ZeroDivisionError:', e)
        pass
    return precision, recall, F1_Score

def data_concatenate(data_term_X, data_fsg_X):
    data_term_fsg_X = []
    for i in range(len(data_term_X)):     
        data_term_fsg_X.append(data_term_X[i] + (data_fsg_X[i]))

    return data_term_fsg_X


"""
Experiment & Setting
"""  
# Dataset
data_name = 'GANNT'
path = "D:/workshop/CS2Trace/dataset/" + data_name

# Directed gSpan mining algorithm
minSup = 0.06 
lower_boundary = 1
upper_boundary = 10

# PV-DBOW model of Doc2Vec
dim = 128 
epochs = 150

# The setting of experiment
n_run = 1
gmm_pv_term_switch = 1 # Defualt 1, learning document representation by gmm_pv, when 0, only DBOW OF Doc2Vec.

# Config experiment dataset parameters
if data_name == 'GANNT':# 17 high-level requirements, 69 low-level requirements, 68 correct links
    category, graph_num, map_num, link = 17, 86, 86, 1173
elif data_name == 'CM1-NASA':# 22 high-level requirements, 53 low-level requirements, 45 correct links
    category, graph_num, map_num, link = 22, 75, 90, 1496  
elif data_name == 'eTour':# 58 user cases, 116 code classes, 308 correct links
    category, graph_num, map_num, link = 58, 174, 366, 17864
elif data_name == 'iTrust':# 131 user cases, 226 code classes(Java), 116 code classes(Jsp), 418(286) correct links(java), 116 correct links(jsp),
#     category, graph_num, link = 131, 665, 69954  
#     category, graph_num, link = 131, 533, 52662 
#     category, graph_num, link = 131, 417, 37466
    category, graph_num, link = 131, 247, 15196
#     category, graph_num, link = 131, 549, 54758
elif data_name == 'EasyClinic_UC_ID':# 30 user cases, 20 interaction diagrams, 63 test cases, 47 class descriptions, 1257 correct links  
    category, graph_num, map_num, link = 30, 50, 56, 780
elif data_name == 'EasyClinic_UC_TC':   
    category, graph_num, map_num, link = 30, 93, 93, 1890
elif data_name == 'EasyClinic_UC_CC':   
    category, graph_num, map_num, link = 30, 77, 123, 2790 
else:
    print('the test data is invalid.')

# Start Experiment 
print("Start Experiment.")  
start_date_time = datetime.datetime.now()
start_time = timeit.default_timer()

# Pre_processed original text
input_term = path + "/{}.txt".format(data_name)
input_term_src = path + "/{}_s.txt".format(data_name)

# Mine FSGs and associate each graph with a set of FSGs
input_graph = path + "/{}_graph".format(data_name)
input_graph_label = path + "/{}_label".format(data_name)
output_fsg = path + "/{}_graph_fsg.txt".format(data_name) 
output_graph_fsg = path + "/{}_graph_fsg_{}.txt".format(data_name, minSup)

# Convert user'minSup format to minSup format of gSpan Algorithm
gspan_minsup = cal_minsup(minSup, graph_num)

# Frequent Sub-Graphs Mining by gSpan Algorithm
args_str = '-s ' + gspan_minsup + ' -l ' + str(lower_boundary) + ' -u' + str(upper_boundary) + ' -d true -w true ' + input_graph 
FLAGS, _ = parser.parse_known_args(args = args_str.split()) 
fgs_mining = main(FLAGS)

# Build graph set
fsg_dict, fsg_num = build_graph_set(input_graph_label, output_fsg, output_graph_fsg)
print("*** Average_model - data: {}, minSup: {}, dim: {}, epochs: {}, FSGs: {} ***".format(data_name, minSup, dim, epochs, fsg_num))
print('***Frequent Sub-Graphs Mining by gSpan Algorithm is Done***')
print('<<<<<<<<<<<<<<<>>>>>>>>>>>>>>>')
print('***Learn Graph Vectors Using PV-DBOW Model of Doc2Vec***')

# Learn graph vectors using Doc2Vec
data_fsg_XX, data_fsg_y = load_graph(output_graph_fsg)
data_term_XX, data_term_y = load_term(input_term_src)

# concatenate terms and subgraphs
data_term_fsg_X = data_concatenate(data_term_XX, data_fsg_XX)

# Unsupervised method: average_model
for run in range(n_run):
    print("*** run = {} ***".format(run))
    if gmm_pv_term_switch:
        # Create gmm_pv class object
        gmm_pv = GMM_PV(data_term_fsg_X)
        gmm_pv.fit(vector_size = dim,
        hs = 0, # Negative sampling
        dbow_words = 1, # train word vectors!
        dm = 0, # Distributed bag of words (= word2vec-Skip-Gram) (dm = 0) or distributed memory (= word2vec-cbow) (dm = 1)
        epochs = epochs, # doc2vec training epochs
        window = 5, # doc2vec window size
        seed = 123, # doc2vec random seed
        random_state = 123, # gmm random seed
        min_count = 0, # minimal number of appearences for a word to be considered
        workers = 2, # doc2vec num workers
        alpha = 0.025, # doc2vec initial learning rate
        min_alpha = 0.025, # doc2vec final learning rate. Learning rate will linearly drop to min_alpha as training progresses.
        n_components = int(category-10), # number of Gaussian mixture components, i.e. Topics
        covariance_type = 'diag', # gmm covariance type
        verbose = 1, # verbosity
        n_init = 1 # gmm number of initializations
        )
#         gmm_pv.save(path="pvtm_model")
        print("GMM Finished fitting")
        # Get document vectors from the Doc2Vec model
        data_term_graph_vec = np.array(gmm_pv.model.docvecs.vectors_docs)
#         print("data_term_graph_vec",data_term_graph_vec)
        # Get distribution of the document over the defined topics 
        # Each row is a single document, each column is one topic. The entries within the matrix are probabilities.
        document_topics = np.array(gmm_pv.gmm.predict_proba(data_term_graph_vec))
        document_topics = document_topics.tolist()
#         print(document_topics.tolist())
    else:
        # Assign a term id or graph id to each graph
        data_term_fsg_X = assign_graph_id(data_term_fsg_X)    
        # Learn graph vectors using PV-DBOW model of Doc2Vec from terms and frequent subgraphs
        d2v_term_fsg = Doc2Vec(vector_size = dim, min_count = 0, workers = 2, dm = 0, epochs = epochs)
        d2v_term_fsg.build_vocab(data_term_fsg_X)
        d2v_term_fsg.train(data_term_fsg_X, total_examples = d2v_term_fsg.corpus_count, epochs = d2v_term_fsg.iter)
        data_term_graph_vec = [d2v_term_fsg.docvecs[idx] for idx in range(len(data_term_fsg_X))]
        # Delete unneeded model memory
        del d2v_term_fsg

    # Calculate cosine similarity of doc_vec
    data_doc_vec_sim = np.array([doc_cosine_sim(data_term_graph_vec[n], 
                                                data_term_graph_vec[m]) for n in range(category) for m in range(category, map_num)]).reshape(link, 1) 

    # Built Labels:1 is link and 0 is not link
    data_y_sim = [[0, 1][data_fsg_y[n] == data_fsg_y[m]] for n in range(category) for m in range(category, map_num)]  
    
    # Evaluation
    best_fscore = 0.00
    for threshold in np.arange(0.0, 1.0, 0.001):
        pred_labels = [int(vec_sim > threshold) for vec_sim in data_doc_vec_sim]
        precision, recall, F1_Score = evaluate_performance(pred_labels)
#         print(threshold, precision, recall, F1_Score)     
        fscore = f1_score(data_y_sim, pred_labels)
        best_fscore = max(fscore, best_fscore)
    print('<<<<<<<<<<<<<<<>>>>>>>>>>>>>>>')    
    print("*** CS2Trace best_fscore: {} ***".format(best_fscore)) 
    
# Remove file for preventing duplicate writes of data
os.remove(output_fsg)
os.remove(output_graph_fsg)

# End Experiment      
end_date_time = datetime.datetime.now()
end_time = timeit.default_timer()
print("*** start date time: {} and end date time: {} ***".format(start_date_time, end_date_time))
print("*** runtime: {}(s) ***".format(round(end_time - start_time, 2)))    

# from sklearn.manifold import TSNE
# import matplotlib.pyplot as plt
#   
# labels = list()
# words = list()
#   
# for embedding in data_term_graph_vec:
# #     print("embedding:", embedding)
#     words.append(embedding)
# for label in data_term_y:  
# #     print("label:",label)  
#     labels.append(label)
#   
# tsne_model = TSNE(perplexity=50, n_components=3, init="pca", n_iter=2000, random_state=0)
# new_values = tsne_model.fit_transform(words)
#   
# x, y = list(), list()
#   
# for value in new_values:
#     x.append(value[0])
#     y.append(value[1])
#   
# plt.figure(figsize=(10, 10))
# area=(50*np.random.rand(20))**2
# for i in range(len(x)):
#     plt.scatter(x[i], y[i],s = area,alpha = 0.5)
#     plt.annotate(labels[i],
#                 xy=(x[i], y[i]),
#                  xytext=(3,4),
#                  textcoords="offset points",
#                  ha="right",
#                  va="bottom")
#   
# #     plt.savefig("./plots/tsne_plot_word2vec.png")
# plt.show()