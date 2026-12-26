#include "draft.hpp"
using namespace by;
int main(int argc,char**argv){
    if(argc!=3)throw runtime_error("BANK.bin TABLE.bin");
    Bank b;b.build(argv[1]);
    vector<U> keys;
    for(auto &p:b.table)keys.push_back(p.first);
    sort(keys.begin(),keys.end());
    ofstream out(argv[2],ios::binary);
    for(U k:keys){
        auto v=b.table.at(k);
        out.write((char*)&k,8);out.write((char*)&v,12);
    }
    out.close();
    if(!out)throw runtime_error("write table");
}
