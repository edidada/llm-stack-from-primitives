CC = cc
CFLAGS = -std=c99 -O2 -Wall -Wextra -Wpedantic -Iinclude
LDLIBS = -lm

BUILD_DIR = build
TEST_BIN = $(BUILD_DIR)/test_attention

all: test

$(TEST_BIN): src/attention.c tests/test_attention.c include/attention.h
	mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) src/attention.c tests/test_attention.c -o $(TEST_BIN) $(LDLIBS)

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all test clean