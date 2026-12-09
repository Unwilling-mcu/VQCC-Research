// SPDX-License-Identifier: Apache-2.0
// Delay unconditional CCX gates through commuting XOR updates. Combine
// t ^= a*b; t ^= a*c into t ^= a*(b^c), restoring both controls.
#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Term {int a,b,t;};
int main(int argc,char**argv) {
    if (argc<2 || argc>3) return 2;
    std::ifstream input(argv[1]);
    if (!input) return 3;
    std::ofstream output;
    if (argc==3) {output.open(argv[2]); if (!output) return 4;}
    std::vector<Term> pending;
    long long fused=0, scanned=0;
    auto flush=[&]() {
        while (!pending.empty()) {
            Term x=pending.back(); pending.pop_back();
            std::vector<int> parity{x.b};
            for (auto it=pending.begin();it!=pending.end();) {
                if (it->t==x.t && (it->a==x.a || it->b==x.a)) {
                    int v=it->a==x.a ? it->b : it->a;
                    auto old=std::find(parity.begin(),parity.end(),v);
                    if(old==parity.end()) parity.push_back(v); else parity.erase(old);
                    it=pending.erase(it); ++fused;
                } else ++it;
            }
            if (parity.empty()) {++fused; continue;}
            if (argc==3) {
                for (size_t i=1;i<parity.size();++i) output<<"CX q"<<parity[i]<<" q"<<parity[0]<<"\n";
                output<<"CCX q"<<x.a<<" q"<<parity[0]<<" q"<<x.t<<"\n";
                for (size_t i=parity.size();i-->1;) output<<"CX q"<<parity[i]<<" q"<<parity[0]<<"\n";
            }
        }
    };
    std::string line;
    while (std::getline(input,line)) {
        int a=-1,b=-1,t=-1; char extra=0;
        bool nonlinear=line.compare(0,4,"CCX ")==0 && std::sscanf(line.c_str(),"CCX q%d q%d q%d %c",&a,&b,&t,&extra)==3;
        bool linear=!pending.empty() && line.compare(0,3,"CX ")==0 && std::sscanf(line.c_str(),"CX q%d q%d %c",&a,&t,&extra)==2;
        if (nonlinear || linear) {
            if (std::any_of(pending.begin(),pending.end(),[&](Term x){return x.a==t || x.b==t || x.t==a || x.t==b;})) flush();
            if (nonlinear) {++scanned; pending.push_back({a,b,t}); continue;}
        } else if (!pending.empty()) flush();
        if (argc==3) output<<line<<'\n';
    }
    flush();
    if (!input.eof() || (argc==3 && !output)) return 5;
    std::cout<<"{\"scanned_ccx\":"<<scanned<<",\"saved_static_ccx\":"<<fused<<"}\n";
}
