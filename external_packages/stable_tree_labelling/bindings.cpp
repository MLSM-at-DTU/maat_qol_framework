#include <boost/python.hpp>
#include "util.h"
#include "stl_python.h"
#include "road_network.h"

#include <iostream>
#include <string>
#include <fstream>


BOOST_PYTHON_MODULE(stable_tree_labelling) {
    using namespace boost::python;
    using namespace std;
    using namespace road_network;
    using namespace stl_python;

    // Expose the Graph class
    class_<Graph>("Graph", no_init)
        .def("node_count", &Graph::node_count)
        .def("edge_count", &Graph::edge_count)
        .def("get_distance", &Graph::get_distance)
    ;
    
    // Expose the ContractionIndex class
    class_<ContractionIndex>("ContractionIndex", no_init);
    
    def("create_graph_from_file", &stl_python::create_graph_from_file);
    def("create_index_from_graph", &stl_python::create_index_from_graph);
    def("create_index_from_file", &stl_python::create_index_from_file);
    def("create_index", &stl_python::create_index); 
    
    def("shortest_path_ch", +[](const std::string& index_file, const boost::python::list& origins, const boost::python::list& destinations) {
        return boost::python::list(stl_python::shortest_path_ch(index_file, origins, destinations));
    });
    def("update_and_shortest_path_ch", +[](const std::string& graph_file, const std::string& index_file, const char& update_type, const boost::python::list& updates_origins, const boost::python::list& updates_destinations, const boost::python::list& old_weights, const boost::python::list& new_weights, const boost::python::list& origins, const boost::python::list& destinations) {
        return boost::python::list(stl_python::update_and_shortest_path_ch(graph_file, index_file, update_type, updates_origins, updates_destinations, old_weights, new_weights, origins, destinations));
    });

}
