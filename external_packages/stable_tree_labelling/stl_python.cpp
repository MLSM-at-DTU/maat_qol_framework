
#include "stl_python.h"
#include "util.h"
#include "road_network.h"

using namespace std;
using namespace road_network;



namespace stl_python {
    using namespace boost::python;

Graph create_graph_from_file (string graph_file) 
{

    // read graph
    fstream fs(graph_file);
    Graph g;
    read_graph(g, fs);
    fs.close();

    return g;
}

ContractionIndex create_index_from_graph (Graph &g) // , float beta, bool write_to_file, string index_file
{
    float beta = 0.2; bool write_to_file = true; string index_file = "index.txt";

    // degree 1 node contraction
    vector<Neighbor> closest;
    g.contract(closest);

    // construct index
    vector<CutIndex> ci;
    g.create_cut_index(ci, beta);
    ContractionIndex con_index(ci, closest);

    if (write_to_file) {
        // write index
        ofstream ofs(index_file);
        con_index.write(ofs);
        ofs.close();
    }

    // return the ch index
    return con_index;
}

ContractionIndex create_index_from_file (string index_file)
{
    ifstream ifs(index_file);
    ContractionIndex con_index(ifs);
    ifs.close(); 
    cout << "Index created from file" << endl;

    return con_index;
}

void create_index (string graph_file, string output_index_file)
{

    // read graph
    fstream fs(graph_file);
    Graph g;
    read_graph(g, fs);
    fs.close();

    float beta = 0.2;

    // degree 1 node contraction
    vector<Neighbor> closest;
    g.contract(closest);

    // construct index
    vector<CutIndex> ci;
    g.create_cut_index(ci, beta);
    ContractionIndex con_index(ci, closest);

    // write index
    ofstream ofs(output_index_file);
    con_index.write(ofs);
    ofs.close();

    return ;

}

boost::python::list shortest_path_ch (string index_file, boost::python::list origins, boost::python::list destinations) 
{
    // read index
    ifstream ifs(index_file);
    ContractionIndex con_index(ifs);
    ifs.close();

    // run queries on the index
    boost::python::list distances;
    for (int i=0; i<boost::python::len(origins); i++) {
        double p = boost::python::extract<int>(origins[i]);
        double q = boost::python::extract<int>(destinations[i]);

        distances.append(con_index.get_distance(p, q));
    }

    return distances;
}

boost::python::list update_and_shortest_path_ch (string graph_file, string index_file, char update_type, boost::python::list updates_origins, boost::python::list updates_destinations, boost::python::list old_weights, boost::python::list new_weights, boost::python::list origins, boost::python::list destinations)
{

    // read graph
    fstream fs(graph_file);
    Graph g;
    read_graph(g, fs);
    fs.close();

    // read index
    ifstream ifs(index_file);
    ContractionIndex con_index(ifs);
    ifs.close();
    double time = util::stop_timer();


    // arrange updates to a vector
    vector<pair<pair<distance_t, distance_t>, pair<NodeID, NodeID> > > updates;
    for (int i=0; i<boost::python::len(updates_origins); i++) {
        int node_o = boost::python::extract<int>(updates_origins[i]);
        int node_d = boost::python::extract<int>(updates_destinations[i]);
        int old_weight = boost::python::extract<int>(old_weights[i]);
        int new_weight = boost::python::extract<int>(new_weights[i]);

        updates.push_back(make_pair(make_pair(old_weight, new_weight), make_pair(node_o, node_d)));
    }

    // run updates
    if (update_type == 'i') {
        // Increase case
        // Pareto Search Algorithm (Increase case)
        g.ParetoSearchInc(con_index, updates);
    } else if (update_type == 'd') {
        // Decrease case
        // Pareto Search Algorithm (Increase case)
        g.ParetoSearchDec(con_index, updates);
    }else {
        cout << "Invalid update type" << endl;
        return boost::python::list();
    }

    boost::python::list distances;
    for (int i=0; i<boost::python::len(origins); i++) {
        double node_o = boost::python::extract<int>(origins[i]);
        double node_d = boost::python::extract<int>(destinations[i]);

        distances.append(con_index.get_distance(node_o, node_d));
    }
    
    return distances;

}

} // update_and_query
    

    