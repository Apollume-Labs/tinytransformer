CXX       ?= g++
CXXFLAGS  ?= -O2
ALL_FLAGS := $(CXXFLAGS) -std=c++17 -Wall -Wextra -I include -MMD -MP

BUILD_DIR := build
LIB       := libtinytransformer.a
TARGET    := tinytransformer
TESTS     := $(BUILD_DIR)/run_tests
TRAINER   := $(BUILD_DIR)/tt_train
MODEL     := models/stories.txt
EMXX      ?= em++
WEB_DIR   := $(BUILD_DIR)/web
WEB_FILES := $(addprefix web/, index.html style.css app.js view.js icon.svg fonts) $(MODEL)

SRCS := $(wildcard src/*.cpp)
OBJS := $(patsubst src/%.cpp, $(BUILD_DIR)/%.o, $(SRCS))

.PHONY: all lib test sanitize train web clean

all: $(TARGET)

lib: $(LIB)

test: $(TESTS)
	./$(TESTS)

# Rebuilds everything with memory and undefined-behaviour checks, then runs the tests.
sanitize:
	$(MAKE) clean
	$(MAKE) test CXXFLAGS="-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all"
	$(MAKE) clean

# Trains the story model again and replaces $(MODEL). Takes one to two minutes.
train: $(TRAINER)
	./$(TRAINER) $(MODEL)

# The web page, in build/web. Needs Emscripten.
web: | $(BUILD_DIR)
	mkdir -p $(WEB_DIR)
	$(EMXX) -O3 -std=c++17 -Wall -Wextra -fwasm-exceptions -I include web/engine.cpp $(SRCS) -lembind \
	  -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=web,node -sDYNAMIC_EXECUTION=0 -sALLOW_MEMORY_GROWTH \
	  -o $(WEB_DIR)/engine.js
	cp -R $(WEB_FILES) $(WEB_DIR)/

$(LIB): $(OBJS)
	ar rcs $@ $^

$(TARGET): $(BUILD_DIR)/main.o $(LIB)
	$(CXX) $(ALL_FLAGS) $< -L. -ltinytransformer -o $@

$(TESTS): $(BUILD_DIR)/tests.o $(LIB)
	$(CXX) $(ALL_FLAGS) $< -L. -ltinytransformer -o $@

$(TRAINER): $(BUILD_DIR)/train.o $(LIB)
	$(CXX) $(ALL_FLAGS) $< -L. -ltinytransformer -o $@

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(ALL_FLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: examples/demo.cpp | $(BUILD_DIR)
	$(CXX) $(ALL_FLAGS) -c $< -o $@

$(BUILD_DIR)/train.o: examples/train.cpp | $(BUILD_DIR)
	$(CXX) $(ALL_FLAGS) -c $< -o $@

$(BUILD_DIR)/tests.o: tests/tests.cpp | $(BUILD_DIR)
	$(CXX) $(ALL_FLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR) $(LIB) $(TARGET)

-include $(wildcard $(BUILD_DIR)/*.d)
