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
                sequences.extend(content.rstrip().split(" "))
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
    if isdirected:
        G = nx.DiGraph()
        G_pos = nx.DiGraph()
    else:
        G = nx.Graph()
        G_pos = nx.Graph()       
## structure graph of words with tokens in dictionary
    for j in range(N):
        for i in range(max(j - size_window + 1, 0), j):
            if G.has_edge(doc_array[i], doc_array[j]):
                if isweighted:
                    ## we added this one before, just increase the weight by one
                    if doc_array[i] != doc_array[j]:
                        G[doc_array[i]][doc_array[j]]['weight'] += 1
            else:
                if doc_array[i] != doc_array[j]:
                    ## new edge. add with weight=1
                    G.add_edge(doc_array[i], doc_array[j], weight = 1)  
           
    return G

# convert the document to bow by sliding the fixed size_window
def get_gow(corpus, isdirected, isweighted, size_window):
    dict_graph_of_words = dict()
#     print('corpus:', corpus)
#     for i in range(len(corpus)):
#         print('corpus[i]:',corpus[i])
    dict_graph_of_words = get_graph_from_document(corpus, isdirected, isweighted, size_window)
        
    return dict_graph_of_words

if __name__=="__main__":
    print("Convert Start!")
    start_date_time = datetime.datetime.now()
    start_time = timeit.default_timer()
    data_name = "GANNT"
    path = "D:/workshop/CS2Trace/dataset/" + data_name
    doc_path = path + "/{}.txt".format(data_name)
    # load source data
    documents, labels = load_documents(doc_path)

    ## built dictionary of corpora in all documents
    dictionary = corpora.Dictionary([documents])
    # parameters of graph of word, default values:
    isdirected = False
    isweighted = False
    size_window = 4
    gow_edge_label = 0
    # convert text files to graph files and save them that a graph file and a label file.
    graph_name = path + "/{}_graph".format(data_name)
    ## process of convert graph_of_words
    dict_graph_of_words = get_gow(documents, isdirected, isweighted, size_window)
    # process the text file to graph file format
    with open(graph_name, "w") as f_graph:  
            ## Parse G to get edges edges(u -> v) between only the tokens.
            for u, v, d in dict_graph_of_words.edges(data = 'weight'):
                f_graph.write("{} {}\n".format(u, v))
            ##  Draw graph of words for each document.
            nx.draw(dict_graph_of_words, with_labels = True)
            plt.savefig("gow.png")
            plt.show()

    
    end_date_time = datetime.datetime.now()
    end_time = timeit.default_timer()
    print("start date time: {} and end date time: {}".format(start_date_time, end_date_time))
    print('Convert Finish!')
    print("runtime: {}(s)".format(round(end_time-start_time, 3)))
