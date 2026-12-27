# 统一构建入口：
#   make all        -> 依次执行全部语言的构建脚本
#   make <lang>     -> 只跑某一种语言（python/cpp/rust/go/typescript/c/java/csharp）
#   make clean      -> 清理各语言构建产物
SHELL := /bin/bash

LANGS := python cpp rust go typescript c java csharp

.PHONY: all clean $(LANGS)

all: $(LANGS)

$(LANGS):
	bash scripts/build_$@.sh

clean:
	rm -rf cpp/build rust/target typescript/dist typescript/node_modules c/build
	rm -rf java/target csharp/bin csharp/obj
	rm -rf python/.pytest_cache python/artifacts python/build python/*.egg-info