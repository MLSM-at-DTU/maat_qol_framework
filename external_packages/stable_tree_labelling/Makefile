CC = g++ -std=c++2a -O3 -Wall -Wextra -pthread -fPIC
TCC = g++ -std=c++2a -ggdb -Wall -Wextra -fPIC
SRC_DIR = stable_tree_labelling/src
INC = $(SRC_DIR)/road_network.cpp $(SRC_DIR)/util.cpp

ADDED_CXXFLAGS = -I/home/${USER}/micromamba/envs/maat/include/python3.11/
#PYTHON = /home/${USER}/micromamba/envs/maat/bin/python
#PYTHON_INCLUDE = -I/home/${USER}/micromamba/envs/maat/include/python3.11
#PYTHON_LIB = -L/home/${USER}/micromamba/envs/maat/lib -lboost_python311 -lpython3.11 -Wl,-rpath,/home/${USER}/micromamba/envs/maat/lib

# Object files
OBJS = road_network.o util.o stl_python.o bindings.o 

all: road_network.o util.o stl_python.o stable_tree_labelling.so

# Compile object files
road_network.o: $(SRC_DIR)/road_network.cpp $(SRC_DIR)/road_network.h
	$(CC) -c $(SRC_DIR)/road_network.cpp -o road_network.o

util.o: $(SRC_DIR)/util.cpp $(SRC_DIR)/util.h
	$(CC) -c $(SRC_DIR)/util.cpp -o util.o

stl_python.o: stl_python.cpp stl_python.h
	$(CC) $(PYTHON_INCLUDE) -I$(SRC_DIR) -c stl_python.cpp -o stl_python.o 

bindings.o: bindings.cpp
	$(CC) $(PYTHON_INCLUDE) -I$(SRC_DIR) -c bindings.cpp -o bindings.o

# Compile Python module using Boost
stable_tree_labelling.so: $(OBJS)
	$(CC) -shared $(ADDED_CXXFLAGS) $(PYTHON_INCLUDE) $(OBJS) -o stable_tree_labelling.so $(PYTHON_LIB) 

clean:
	rm $(SRC_DIR)/*.o ./*.so