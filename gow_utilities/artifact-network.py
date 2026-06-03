import os
import timeit
import datetime
import networkx as nx
import matplotlib.pyplot as plt
from gensim import corpora


# load document form of both their content and labels"""
def load_documents(file_name):
    labels, sequences = [], []
    with open(file_name, 'r', encoding= 'utf8') as f_graph:
        for line in f_graph:
            label, content = line.split("\t")
            if content != "\n":
                labels.append(label)
#                 sequences.append(content.rstrip().split(" "))
                sequences.append(content)
    return sequences, labels

#  doc_str is a string (i.e the document), doc_str should have more words than size_window
def get_graph_from_document(doc_str, isdirected, isweighted, size_window):
#     doc_array = str(doc_str).split(",")
    doc_array = []
    for i in range (len(doc_str)):
        doc_array.append(doc_str[i])
    N = len(doc_array)
    # set two types of graph of words(bow), 
    # G: structure graph of words with tokens in dictionary
    # G_pos: structure graph of words with the position of tokens in dictionary
    # directed
    if isdirected:
        G = nx.DiGraph()
        G_pos = nx.DiGraph()
     
        # structure graph of words with tokens in dictionary
#         for j in range(N):
#             for i in range(max(j - size_window + 1, 0), j):
#                 if G.has_edge(doc_array[i], doc_array[j]):
#                     if isweighted:
#                         ## we added this one before, just increase the weight by one
#                         if doc_array[i] != doc_array[j]:
#                             G[doc_array[i]][doc_array[j]]['weight'] += 1
#                 else:
#                     if doc_array[i] != doc_array[j]:
#                         ## new edge. add with weight=1
#                         G.add_edge(doc_array[i], doc_array[j], weight = 1)  

        # structure graph of words with the position of tokens in dictionary                
        for j in range(N):
            for i in range(max(j - size_window + 1, 0), j):
                if G_pos.has_edge(doc_array[i], doc_array[j]):
                    if isweighted:
                        ## we added this one before, just increase the weight by one
                        if doc_array[i] != doc_array[j]:
                            G_pos[i][j]['weight'] += 1
                else:
                    if doc_array[i] != doc_array[j]:
                        ## new edge. add with weight=1
                        G_pos.add_edge(i, j, weight = 1)     
    # undirected
    else:
        G = nx.Graph()
        G_pos = nx.Graph()  
        for j in range(N):
            for i in range(max(j - size_window + 1, 0), j):
                if G_pos.has_edge(doc_array[i], doc_array[j]):
                    if isweighted:
                        # we added this one before, just increase the weight by one
                        # if not self-edge
                        if doc_array[i] != doc_array[j]:
                            G_pos[i][j]['weight'] += 1
                else:
                    if doc_array[i] != doc_array[j]:
                        ## new edge. add with weight=1
                        G_pos.add_edge(j, i, weight = 1)
                        G_pos.add_edge(i, j, weight = 1)  
        
        
        
             
    return G_pos#, G

# convert the document to bow by sliding the fixed size_window
def get_gow(corpus, isdirected, isweighted, size_window):
    dict_graph_of_words = dict()
#     print('corpus:', corpus)
    for i in range(len(corpus)):
#         print('corpus[i]:',corpus[i])
        dict_graph_of_words[i] = get_graph_from_document(corpus[i], isdirected, isweighted, size_window)
        
    return dict_graph_of_words

if __name__=="__main__":
    print("Convert Start!")
    start_date_time = datetime.datetime.now()
    start_time = timeit.default_timer()
    data_name = "CM1-NASA"
#     data_name = "test"
    path = "D:/workshop/CS2Trace/dataset/" + data_name
    doc_path = path + "/{}.txt".format(data_name)
    # load source data
    documents, labels = load_documents(doc_path)
#     print('documents, labels',documents, labels)
    stoplist=set('for a of the and to in'.split())
    texts=[ [word for word in document.lower().split() if word not in stoplist ] for document in documents]
    # print('texts:',len(texts))
    ## built dictionary of corpora in all documents
    dictionary = corpora.Dictionary(texts)
    # parameters of graph of word, default values:
    isdirected = True
    isweighted = False
    size_window = 4
    gow_edge_label = 0
    # convert text files to graph files and save them that a graph file and a label file.
    graph_name = path + "/{}_graph".format(data_name)
    label_name = path + "/{}_label".format(data_name)
    ## process of convert graph_of_words
    dict_graph_of_words = get_gow(texts, isdirected, isweighted, size_window)
    # process the text file to graph file format
    # t # <graph_id>
    # v <node_id> <node_label>
    # e <node_output_id> <node_input_id> <edge_label>
    with open(graph_name, "w") as f_graph:  
        for i in range(len(texts)):                    
            f_graph.write("t # {}\n".format(i))
            ## 
            for j in range (len(texts[i])):
                token_id = dictionary.token2id[texts[i][j]]
#                 graph_id_list.append((j, token_id))
#                 print('v', j, token_id)
                f_graph.write("v {} {}\n".format(j, token_id))
            ## Parse G_pos to get edges(u -> v) between the position tokens.   
            for u, v, d in dict_graph_of_words[i].edges(data = 'weight'):
                f_graph.write("e {} {} {}\n".format(u, v, gow_edge_label)) 
        # end of graph file
        f_graph.write("t # -1\n")
#             ## Parse G to get edges edges(u_id -> v_id) between only the tokens.
#             for u, v, d in dict_graph_of_words[i].edges(data = 'weight'):
#                 u_id = dictionary.token2id[u]
#                 v_id = dictionary.token2id[v]
#                 f_graph.write("e {} {} {}\n".format(u_id, v_id, gow_label))
#             ##  Draw graph of words for each document.
#             nx.draw(dict_graph_of_words[i], with_labels = True)
#             plt.savefig("gow.png")
#             plt.show()
    ## process the text file to label file format
    ## <graph_label><tab><graph_id>
    with open(label_name, "w") as f_label:
        for i in range(len(texts)):  
            f_label.write("{}\t{}\n".format(labels[i], i))    
    
    end_date_time = datetime.datetime.now()
    end_time = timeit.default_timer()
    print("start date time: {} and end date time: {}".format(start_date_time, end_date_time))
    print('Convert Finish!')
    print("runtime: {}(s)".format(round(end_time-start_time, 3)))
