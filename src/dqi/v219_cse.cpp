// SPDX-License-Identifier: Apache-2.0
// Common products over restored XOR frames. All arithmetic equality comparisons
// use exact integer vectors, even when the unordered lookup tables rehash.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

using std::string;
using std::vector;

struct Gates {
    string original;
    int target=-1;
    vector<int> extra;
    bool removed=false;
};

struct Frame {
    vector<int> atoms;
    int id=0;
};

struct Search {
    vector<Gates> lines;
    vector<Frame> frames;
    vector<int> last_read;
    std::map<vector<int>,int> names;
    std::unordered_map<uint64_t,vector<int>> previous;
    int counter=1;
    long long fused=0, cancelled=0, charged=0;
    std::ostream& output;

    explicit Search(std::ostream& stream):output(stream) {}
    int fresh() { return ++counter; }
    void extend(int q) {
        while (int(frames.size())<=q) {
            int n=fresh();
            frames.push_back({{n},n});
            last_read.push_back(-1);
        }
    }
    void affine(int t,const vector<int>& mask) {
        vector<int> value;
        std::set_symmetric_difference(frames[t].atoms.begin(),frames[t].atoms.end(),
                                      mask.begin(),mask.end(),std::back_inserter(value));
        if (value.size()>24) { int n=fresh(); frames[t]={{n},n}; return; }
        frames[t].atoms=std::move(value);
        frames[t].id=0;
    }
    int identity(int q) {
        auto& f=frames[q];
        if (!f.id) {
            if (f.atoms.size()==1) f.id=f.atoms.front();
            else {
                int& n=names[f.atoms];
                if (!n) n=fresh();
                f.id=n;
            }
        }
        return f.id;
    }
    void flush() {
        for (auto& gate:lines) {
            if (gate.removed) continue;
            for (int u:gate.extra) output<<"CX q"<<gate.target<<" q"<<u<<"\n";
            output<<gate.original<<"\n";
            for (int u:gate.extra) output<<"CX q"<<gate.target<<" q"<<u<<"\n";
        }
        lines.clear(); frames.clear(); last_read.clear(); names.clear(); previous.clear(); counter=1;
    }
    void process(const string& line) {
        int q[3]={}, n=0;
        size_t pos=line.find(' ');
        string op=line.substr(0,pos);
        // Strict grammar: no motion across conditions, measurement, classical
        // writes or unknown operands. Each block acts in one fixed control scope.
        bool supported=op=="CCX"||op=="CX"||op=="X"||op=="Z"||op=="CZ"||op=="CCZ"||op=="SWAP";
        if (supported && pos!=string::npos) {
            while (pos<line.size()) {
                if (n==3||line.compare(pos,2," q")!=0) { supported=false;break; }
                pos+=2;
                if(pos==line.size() || line[pos]<'0'||line[pos]>'9') {supported=false;break;}
                int val=0;
                while(pos<line.size()&&line[pos]>='0'&&line[pos]<='9') {
                    val=val*10+line[pos++]-'0';
                    if (val>16384) {supported=false;break;}
                }
                if(!supported) break;
                q[n++]=val;
            }
        }
        int expected=op=="X"||op=="Z"?1:op=="CCX"||op=="CCZ"?3:2;
        if (!supported||n!=expected || (n>=2 && q[0]==q[1]) || (n==3 && (q[2]==q[0]||q[2]==q[1]))) {
            if(!lines.empty()) flush();
            output<<line<<"\n";return;
        }
        if(lines.size()>=16384) flush();
        for(int k=0;k<n;k++) extend(q[k]);
        int i=int(lines.size()); lines.push_back({line,-1,{},false});
        if(op=="CCX") {
            ++charged;
            int a=identity(q[0]), b=identity(q[1]),t=q[2];
            uint64_t key=(uint64_t(std::min(a,b))<<32)|uint32_t(std::max(a,b));
            auto& group=previous[key];
            bool matched=false;
            for(auto it=group.rbegin();it!=group.rend();++it) {
                int j=*it; auto& first=lines[j];
                // Equality of the control functions is proved symbolically;
                // moving the target XOR back requires the target to be unread
                // from the earlier product through the later product.
                if(j<=last_read[t]) break;
                if(first.removed) continue;
                if(first.target==t) {
                    if(!first.extra.empty()) continue;
                    first.removed=lines[i].removed=true;
                    ++cancelled;
                } else {
                    first.extra.push_back(t); lines[i].removed=true;
                    ++fused;
                }
                matched=true; break;
            }
            if(!matched) { lines[i].target=t;group.push_back(i); }
            // Fresh arbitrary function safely forgets correlations on a write.
            int label=fresh(); frames[t]={{label},label};
            last_read[q[0]]=last_read[q[1]]=i;
        } else if(op=="CX") {
            last_read[q[0]]=i; affine(q[1],frames[q[0]].atoms);
        } else if(op=="X") {
            affine(q[0],{1}); // Coordinate 1 is the constant one.
        } else if(op=="SWAP") {
            last_read[q[0]]=last_read[q[1]]=i;std::swap(frames[q[0]],frames[q[1]]);
        } else {
            for(int k=0;k<n;k++) last_read[q[k]]=i;
        }
    }
};

int main(int argc,char** argv) {
    if(argc!=3)return 2;
    std::ifstream source(argv[1]);std::ofstream out(argv[2]);
    if(!source||!out)return 3;
    Search search(out);
    string line;while(std::getline(source,line))search.process(line);
    search.flush();out.flush();
    std::cout<<"{\"common_products\":"<<search.fused<<",\"cancelled_pairs\":"<<search.cancelled
             <<",\"analyzed_ccx\":"<<search.charged<<"}\n";
    return source.bad()||!out ? 4:0;
}
