// Isolated CPU tokenizer for the small Muse vocabulary. No context, sampling,
// execution of generated text or opening any transformer weights.
#include <llama.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static bool write32(int32_t x) {
    return std::fwrite(&x, sizeof(x), 1, stdout) == 1;
}

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const std::string action(argv[2]);
    if (action != "encode" && action != "decode") return 2;
    llama_log_set([](ggml_log_level, const char *, void*) {}, nullptr);
    llama_backend_init();
    auto p = llama_model_default_params();
    p.vocab_only = true;
    p.n_gpu_layers = 0;
    auto* model = llama_model_load_from_file(argv[1],p);
    if (!model) return 3;
    const auto* vocab = llama_model_get_vocab(model);
    constexpr int32_t V=202048, BOS=200000, MAX=16384;
    if (!vocab || llama_vocab_bos(vocab)!=BOS || llama_vocab_n_tokens(vocab)!=V) return 4;
    uint32_t n=0;
    if (std::fread(&n,4,1,stdin)!=1 || !n) return 5;
    std::vector<llama_token> ids;
    if (action=="encode") {
        if (n>65536) return 6;
        std::string s(n,'\0');
        if (std::fread(s.data(),1,n,stdin)!=n || std::fgetc(stdin)!=EOF) return 7;
        ids.resize(MAX);
        int32_t count=llama_tokenize(vocab,s.data(),int32_t(n),ids.data(),MAX,false,true);
        if (count<=0 || count>MAX) return 8;
        ids.resize(count);
        std::vector<int32_t> stops;
        for (int32_t i=0;i<V;++i) if (llama_vocab_is_eog(vocab,i)) stops.push_back(i);
        if (stops.empty() || !write32(int32_t(stops.size())) || !write32(count+1)) return 9;
        for (auto x:stops) if (!write32(x)) return 10;
        if (!write32(BOS)) return 11;
        for (auto x:ids) if (x<0 || x>=V || x==BOS || !write32(x)) return 12;
    } else {
        if (n>MAX) return 13;
        ids.resize(n);
        if (std::fread(ids.data(),sizeof(llama_token),n,stdin)!=n || std::fgetc(stdin)!=EOF) return 14;
        for (auto x:ids) if (x<0 || x>=V) return 15;
        std::string text(1<<20,'\0');
        auto count=llama_detokenize(vocab,ids.data(),int32_t(n),text.data(),int32_t(text.size()),false,true);
        if (count<0 || count>int32_t(text.size())) return 16;
        if (std::fwrite(text.data(),1,count,stdout)!=size_t(count)) return 17;
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
