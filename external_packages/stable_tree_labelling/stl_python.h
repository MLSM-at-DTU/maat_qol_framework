#ifndef SBT_PYTHON_H
#define SBT_PYTHON_H
#include <boost/python.hpp>

#include <iostream>
#include <string>
#include <fstream>
#include "road_network.h"


namespace stl_python {

    using namespace boost::python;
    using namespace std;
    using namespace road_network;
    
    Graph create_graph_from_file (string graph_file);
    ContractionIndex create_index_from_file (string index_file);
    ContractionIndex create_index_from_graph (Graph &g); // , float beta = 0.2, bool write_to_file = false, string index_file = "index.txt"
    void create_index (string graph_file, string output_index_file);

    boost::python::list shortest_path_ch(string index_file, boost::python::list fea1, boost::python::list fea2);
    boost::python::list update_and_shortest_path_ch (string graph_file, string index_file, char update_type, boost::python::list updates_origins, boost::python::list updates_destinations, boost::python::list old_weights, boost::python::list new_weights, boost::python::list origins, boost::python::list destinations);

} // update_and_query

#endif // UPDATE_AND_QUERY_H