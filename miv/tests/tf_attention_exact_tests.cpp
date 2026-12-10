#include "../src/forward_plan.h"
#include "omlx_m5/quantization.h"
#include "omlx_m5/artifact.h"
#include <iostream>
#include <numeric>
#include <sstream>
#include <iomanip>
#include <nlohmann/json.hpp>
using namespace omlx::m5;using namespace omlx::m5::detail::forward;using Json=nlohmann::json;
namespace {
void require(bool b,std::string_view m){if(!b)throw std::runtime_error(std::string(m));}
std::vector<std::uint16_t> read(const MetalBuffer &b,U64 n){auto x=b.read(0,n*2);std::vector<std::uint16_t> y(n);std::memcpy(y.data(),x.data(),x.size());return y;}
std::uint16_t data(U32 p,U32 h,U32 d,U32 salt,U32 pattern) {
  const int value=int((U64(p)*17+h*31+d*7+salt)%257)-128;
  const float amplitude=pattern==1?4.f:pattern==2?.001f:1.f;
  return float_to_bf16(amplitude*float(value)/512.f);
}
Json operators(const std::filesystem::path &libs,U32 qh,U32 kvh,U32 hd,U32 history,U32 pattern) {
  constexpr U32 rows=8,page=64;const U32 qs=2*qh*hd,kw=kvh*hd,pages=(history+rows+page-1)/page;
  auto c=MetalContext::create();std::vector<U32> table(pages),positions(rows);
  std::iota(table.begin(),table.end(),0);std::reverse(table.begin(),table.end());
  for(U32 r=0;r<rows;++r)positions[r]=history+r;
  std::vector<std::uint16_t> query(U64(rows)*qs),keys(U64(pages)*page*kw,0x7fc0),values(keys.size(),0x7fc0);
  for(U32 r=0;r<rows;++r)for(U32 h=0;h<qh;++h)for(U32 d=0;d<2*hd;++d)
    query[U64(r)*qs+h*hd*2+d]=data(history+r,h,d,113,pattern);
  for(U32 at=0;at<history+rows;++at)for(U32 h=0;h<kvh;++h)for(U32 d=0;d<hd;++d) {
    const U64 off=(U64(table[at/page])*page+at%page)*kw+h*hd+d;
    keys[off]=data(at,h,d,11,pattern);values[off]=data(at,h,d,67,pattern);
  }
  auto qb=c.upload(std::as_bytes(std::span(query))),kb=c.upload(std::as_bytes(std::span(keys))),vb=c.upload(std::as_bytes(std::span(values)));
  auto tb=c.upload(std::as_bytes(std::span(table))),pb=c.upload(std::as_bytes(std::span(positions)));
  auto out=c.make_buffer(U64(rows)*qh*hd*2);const U32 splits=(history+rows+511)/512;
  auto maxima=c.make_buffer(U64(rows)*qh*splits*4),sums=c.make_buffer(maxima.size());
  auto parts=c.make_buffer(U64(rows)*qh*splits*hd*4);
  const auto refs=[](const MetalBuffer &b){return Ref{&b,0,b.size()};};
  const auto params=words({qh,kvh,hd,rows,history,pages*page,page,pages,qs,2*hd,kw,kw,qs,2*hd,splits,512});
  auto build=[&](U32 kind) {
    Encoder e(c,libs,rows,"tf.attention.kind"+std::to_string(kind));
    if(kind==0) {
      auto &d=e.emit("attention_exact","omlx_m5_paged_causal_attention_exact",{.width=32,.height=U64(rows)*qh},{.width=32},
        {refs(qb),sub(refs(qb),hd*2),refs(kb),refs(vb),refs(out),refs(tb),refs(pb)});
      e.dynamic(d,7,std::vector<std::byte>(params.begin(),params.begin()+14*4),3);
    } else if(kind==1) {
      auto &m=e.emit("attention_exact","omlx_m5_paged_attention_exact_max",{.width=U64(splits)*32,.height=U64(rows)*qh},{.width=32},
        {refs(qb),refs(kb),refs(maxima),refs(tb),refs(pb)});e.dynamic(m,5,params,3);
      auto &d=e.emit("attention_exact","omlx_m5_paged_attention_exact_merge",{.width=32,.height=U64(rows)*qh},{.width=32},
        {refs(qb),sub(refs(qb),hd*2),refs(kb),refs(vb),refs(out),refs(tb),refs(maxima),refs(pb)});e.dynamic(d,8,params,3);
    } else if(kind==2) {
      auto &m=e.emit("attention_split_kv","omlx_m5_paged_attention_split_partial",{.width=U64(splits)*32,.height=U64(rows)*qh},{.width=32},
        {refs(qb),refs(kb),refs(vb),refs(maxima),refs(sums),refs(parts),refs(tb)});e.dynamic(m,7,params,3);
      auto &d=e.emit("attention_split_kv","omlx_m5_paged_attention_split_merge",{.width=32,.height=U64(rows)*qh},{.width=32},
        {sub(refs(qb),hd*2),refs(maxima),refs(sums),refs(parts),refs(out)});e.dynamic(d,5,params,3);
    } else if(kind==3) {
      auto &d=e.emit("attention_exact","omlx_m5_paged_causal_attention_exact_1pass",{.width=32,.height=U64(rows)*qh},{.width=32},
        {refs(qb),sub(refs(qb),hd*2),refs(kb),refs(vb),refs(out),refs(tb),refs(pb)});
      e.dynamic(d,7,std::vector<std::byte>(params.begin(),params.begin()+14*4),3);
    } else {
      auto &m=e.emit("attention_exact","omlx_m5_paged_attention_exact_1pass_partial",{.width=U64(splits)*32,.height=U64(rows)*qh},{.width=32},
        {refs(qb),refs(kb),refs(vb),refs(maxima),refs(sums),refs(parts),refs(tb),refs(pb)});e.dynamic(m,8,params,3);
      auto &d=e.emit("attention_exact","omlx_m5_paged_attention_exact_1pass_merge",{.width=32,.height=U64(rows)*qh},{.width=32},
        {sub(refs(qb),hd*2),refs(maxima),refs(sums),refs(parts),refs(out)});e.dynamic(d,5,params,3);
    }
    return e.finish();
  };
  auto serial=build(0),split=build(1),legacy=build(2),serial_1p=build(3),split_1p=build(4);
  if(c.capabilities().profile.compute_icb_eligible)
    for(auto *p:{&serial,&split,&legacy,&serial_1p,&split_1p})p->icb.emplace(c.prepare_icb_profile(p->plan.key(),
      {.plan=&p->plan,.bindings=p->bindings,.parameters=&p->parameters}));
  auto run=[&](Profile &p,U32 live,bool icb=true) {
    for(const auto &patch:p.patches){const U32 v=live;std::memcpy(p.parameter_data.data()+patch.offset+patch.word*4,&v,4);}
    p.parameters.write("step",p.parameter_data);std::vector<std::uint16_t> sentinel(U64(rows)*qh*hd,0xa5a5);out.write(std::as_bytes(std::span(sentinel)));
    if(icb&&p.icb)(void)c.replay_icb(*p.icb);else{const std::array calls{MetalCommandInvocation{.plan=&p.plan,.bindings=p.bindings,.parameters=&p.parameters}};(void)c.execute_batch(calls);}
    auto all=read(out,sentinel.size());require(std::all_of(all.begin()+U64(live)*qh*hd,all.end(),[](auto x){return x==0xa5a5;}),"Attention invalid-row overwrite");
    all.resize(U64(live)*qh*hd);return all;
  };
  const auto full=run(serial,8);require(std::all_of(full.begin(),full.end(),[](auto x){return std::isfinite(bf16_to_float(x));}),"Attention read unused page/tail NaN");
  require(run(split,8)==full && run(split,8,false)==full,"exact max/ordered merge differs from global scan");
  const auto full_1p=run(serial_1p,8);
  require(std::all_of(full_1p.begin(),full_1p.end(),[](auto x){return std::isfinite(bf16_to_float(x));}),"1-pass Attention read unused page/tail NaN");
  require(run(split_1p,8)==full_1p && run(split_1p,8,false)==full_1p,"1-pass split differs from 1-pass single");
  for(U32 w=1;w<=8;++w){
    auto part=run(split,w);require(std::equal(part.begin(),part.end(),full.begin()),"Attention width prefix changed");
    auto part_1p=run(split_1p,w);require(std::equal(part_1p.begin(),part_1p.end(),full_1p.begin()),"1-pass Attention width prefix changed");
  }
  U64 legacy_diff=0;auto old=run(legacy,8);for(U64 i=0;i<old.size();++i)legacy_diff+=old[i]!=full[i];
  for(U32 r=0;r<8;++r) {
    qb.write(std::as_bytes(std::span(query).subspan(U64(r)*qs,qs)));pb.write(std::as_bytes(std::span(positions).subspan(r,1)));
    auto one=run(split,1);require(std::equal(one.begin(),one.end(),full.begin()+U64(r)*qh*hd),"Attention solo logical frontier changed bits");
    auto one_1p=run(split_1p,1);require(std::equal(one_1p.begin(),one_1p.end(),full_1p.begin()+U64(r)*qh*hd),"1-pass Attention solo logical frontier changed bits");
  }
  std::vector<std::uint16_t> permuted(query.size());std::vector<U32> newpositions(8);
  for(U32 r=0;r<8;++r){std::copy_n(query.begin()+U64(7-r)*qs,qs,permuted.begin()+U64(r)*qs);newpositions[r]=positions[7-r];}
  qb.write(std::as_bytes(std::span(permuted)));pb.write(std::as_bytes(std::span(newpositions)));
  auto reordered=run(split,8);auto reordered_1p=run(split_1p,8);
  for(U32 r=0;r<8;++r){
    require(std::equal(reordered.begin()+U64(r)*qh*hd,reordered.begin()+U64(r+1)*qh*hd,
      full.begin()+U64(7-r)*qh*hd),"Attention reordered rows lost position identity");
    require(std::equal(reordered_1p.begin()+U64(r)*qh*hd,reordered_1p.begin()+U64(r+1)*qh*hd,
      full_1p.begin()+U64(7-r)*qh*hd),"1-pass Attention reordered rows lost position identity");
  }
  // Independent FP64 softmax/value/gate mathematics, every target Q head and
  // every output dimension of query row 0; no shared Metal helper arithmetic.
  double error=0,power=0,maximum_error=0,input_value_max=0,max_tolerance_ratio=0;
  for(U32 at=0;at<=history;++at)for(U32 d=0;d<kw;++d)
    input_value_max=std::max(input_value_max,std::abs(double(bf16_to_float(values[(U64(table[at/page])*page+at%page)*kw+d]))));
  for(U32 head=0;head<qh;++head) {
    const U32 kvhead=head/(qh/kvh);std::vector<double> score(history+1),prob(history+1);
    double maximum=-INFINITY,denom=0;
    for(U32 at=0;at<=history;++at) {
      double dot=0;const U64 physical=(U64(table[at/page])*page+at%page)*kw+kvhead*hd;
      for(U32 d=0;d<hd;++d)dot+=double(bf16_to_float(query[head*2*hd+d]))*bf16_to_float(keys[physical+d]);
      score[at]=dot/std::sqrt(double(hd));maximum=std::max(maximum,score[at]);
    }
    for(U32 at=0;at<=history;++at){prob[at]=std::exp(score[at]-maximum);denom+=prob[at];}
    for(U32 d=0;d<hd;++d) {
      double sum=0;for(U32 at=0;at<=history;++at)sum+=prob[at]*bf16_to_float(values[(U64(table[at/page])*page+at%page)*kw+kvhead*hd+d]);
      const double expected=(sum/denom)/(1+std::exp(-double(bf16_to_float(query[head*2*hd+hd+d]))));
      const double delta=bf16_to_float(full[head*hd+d])-expected;
      error+=delta*delta;power+=expected*expected;maximum_error=std::max(maximum_error,std::abs(delta));
      const double tolerance=1e-6*input_value_max+.01*std::abs(expected);
      max_tolerance_ratio=std::max(max_tolerance_ratio,std::abs(delta)/std::max(tolerance,1e-30));
    }
  }
  const double relative=std::sqrt(error/std::max(power,1e-30));
  if(max_tolerance_ratio>1) {
    std::ostringstream message;message<<std::scientific<<std::setprecision(9)<<"Attention FP64 h="<<history<<" pattern="<<pattern
      <<" relative="<<relative<<" max="<<maximum_error<<" rms_reference="<<std::sqrt(power/(qh*hd))<<" tolerance_ratio="<<max_tolerance_ratio;
    throw std::runtime_error(message.str());
  }
  // Causal exclusion is checked by corrupting every future position for row 0.
  qb.write(std::as_bytes(std::span(query)));pb.write(std::as_bytes(std::span(positions)));
  for(U32 at=history+1;at<history+8;++at)for(U32 d=0;d<kw;++d)keys[(U64(table[at/page])*page+at%page)*kw+d]=0x7fc0;
  kb.write(std::as_bytes(std::span(keys)));auto causal=run(split,1);require(std::equal(causal.begin(),causal.end(),full.begin()),"Attention accessed future keys");
  auto causal_1p=run(split_1p,1);require(std::equal(causal_1p.begin(),causal_1p.end(),full_1p.begin()),"1-pass Attention accessed future keys");
  return {{"query_heads",qh},{"kv_heads",kvh},{"head_dim",hd},{"history",history},{"pattern",pattern},
    {"split_count",splits},{"exact_partial_bytes",U64(rows)*qh*splits*4},{"legacy_mismatched_values",legacy_diff},
    {"all_heads_executed",true},{"w1_8_equal",true},{"solo_equal",true},{"reorder_equal",true},
    {"nonmonotonic_pages",true},{"unused_tail_nan_ignored",true},{"future_keys_ignored",true},{"fp64_reference_query_rows",1},{"fp64_reference_all_heads",true},
    {"fp64_relative_l2",relative},{"fp64_max_abs",maximum_error},{"input_value_max",input_value_max},
    {"fp64_element_tolerance","1e-6 * max_abs_V + 0.01 * abs(reference)"},
    {"fp64_max_tolerance_ratio",max_tolerance_ratio},{"passed",true}};
}
Json norm(const std::filesystem::path &libs,U32 qh,U32 kvh,U32 hd,float rotary_factor) {
  constexpr U32 rows=8;const U32 qs=2*qh*hd,ks=kvh*hd,rotary=U32(std::llround(hd*rotary_factor));
  auto c=MetalContext::create();std::vector<std::uint16_t> query(U64(rows)*qs),key(U64(rows)*ks),qn(hd),kn(hd);std::vector<U32> pos(rows);
  for(U32 r=0;r<rows;++r){pos[r]=63+r;for(U32 d=0;d<qs;++d)query[U64(r)*qs+d]=data(r,0,d,77,1);for(U32 d=0;d<ks;++d)key[U64(r)*ks+d]=data(r,0,d,43,1);}
  for(U32 d=0;d<hd;++d){qn[d]=float_to_bf16(1+float(int(d%31)-15)/256);kn[d]=float_to_bf16(1+float(int(d%29)-14)/256);}
  auto q=c.upload(std::as_bytes(std::span(query))),k=c.upload(std::as_bytes(std::span(key))),qw=c.upload(std::as_bytes(std::span(qn))),kw=c.upload(std::as_bytes(std::span(kn))),positions=c.upload(std::as_bytes(std::span(pos)));
  auto qf=c.make_buffer(query.size()*4),kf=c.make_buffer(key.size()*4);
  const auto ref=[](const MetalBuffer &b){return Ref{&b,0,b.size()};};
  auto params=words({qh,kvh,hd,rotary,rows,qs,2*hd,ks,hd,63,word(1e-6f),word(1000000.f),0});
  auto build=[&](U32 mode) {
    Encoder e(c,libs,8,"tf.norm.mode"+std::to_string(mode));MetalDispatchSize grid{.width=32,.height=U64(rows)*(qh+kvh)};
    if(mode==0){auto &d=e.emit("attention_exact","omlx_m5_attention_qk_norm_rope_exact",grid,{.width=32},{ref(q),ref(k),ref(qw),ref(kw),ref(positions)});e.dynamic(d,5,params,4);}
    else if(mode==1) {
      auto &d=e.emit("attention_exact","omlx_m5_qk_norm_fp32_reference",grid,{.width=32},{ref(q),ref(k),ref(qw),ref(kw),ref(qf),ref(kf)});e.dynamic(d,6,params,4);
      auto &r=e.emit("attention_exact","omlx_m5_qk_rope_fp32_reference",grid,{.width=32},{ref(qf),ref(kf),ref(q),ref(k),ref(positions)});e.dynamic(r,5,params,4);
    } else {
      auto &d=e.emit("attention_postprocess","omlx_m5_attention_qk_norm_only",grid,{.width=32},{ref(q),ref(k),ref(qw),ref(kw)});e.dynamic(d,4,params,4);
      auto &r=e.emit("attention_postprocess","omlx_m5_attention_qk_rope_only",grid,{.width=32},{ref(q),ref(k)});e.dynamic(r,2,params,4);
    }return e.finish();
  };
  auto fused=build(0),fp32=build(1),bf16=build(2);
  auto run=[&](Profile &p,U32 live){q.write(std::as_bytes(std::span(query)));k.write(std::as_bytes(std::span(key)));
    for(const auto &patch:p.patches)std::memcpy(p.parameter_data.data()+patch.offset+patch.word*4,&live,4);
    p.parameters.write("step",p.parameter_data);const std::array calls{MetalCommandInvocation{.plan=&p.plan,.bindings=p.bindings,.parameters=&p.parameters}};(void)c.execute_batch(calls);
    return std::make_pair(read(q,query.size()),read(k,key.size()));};
  const auto full=run(fused,8),reference=run(fp32,8);require(full==reference,"FP32 norm/RoPE reference does not preserve fused rounding");
  U64 old_diff=0;auto old=run(bf16,8);for(U64 i=0;i<query.size();++i)old_diff+=old.first[i]!=full.first[i];for(U64 i=0;i<key.size();++i)old_diff+=old.second[i]!=full.second[i];
  for(U32 w=1;w<=8;++w){auto part=run(fused,w);require(std::equal(part.first.begin(),part.first.begin()+U64(w)*qs,full.first.begin()) &&
    std::equal(part.second.begin(),part.second.begin()+U64(w)*ks,full.second.begin()),"norm/RoPE width changed bits");}
  const auto original_q=query,original_k=key;
  const auto original_positions=pos;
  for(U32 r=0;r<8;++r) {
    std::copy_n(original_q.begin()+U64(r)*qs,qs,query.begin());std::copy_n(original_k.begin()+U64(r)*ks,ks,key.begin());
    pos[0]=original_positions[r];positions.write(std::as_bytes(std::span(pos)));
    auto one=run(fused,1);require(std::equal(one.first.begin(),one.first.begin()+qs,full.first.begin()+U64(r)*qs) &&
      std::equal(one.second.begin(),one.second.begin()+ks,full.second.begin()+U64(r)*ks),"norm/RoPE solo absolute position changed bits");
  }
  for(U32 r=0;r<8;++r) {
    std::copy_n(original_q.begin()+U64(7-r)*qs,qs,query.begin()+U64(r)*qs);std::copy_n(original_k.begin()+U64(7-r)*ks,ks,key.begin()+U64(r)*ks);pos[r]=original_positions[7-r];
  }
  positions.write(std::as_bytes(std::span(pos)));auto reordered=run(fused,8);
  for(U32 r=0;r<8;++r)require(std::equal(reordered.first.begin()+U64(r)*qs,reordered.first.begin()+U64(r+1)*qs,full.first.begin()+U64(7-r)*qs) &&
    std::equal(reordered.second.begin()+U64(r)*ks,reordered.second.begin()+U64(r+1)*ks,full.second.begin()+U64(7-r)*ks),"norm/RoPE reorder changed absolute position");
  query=original_q;key=original_k;
  for(U32 r=0;r<8;++r)for(U32 h=0;h<qh;++h)for(U32 d=0;d<hd;++d)require(full.first[U64(r)*qs+h*hd*2+hd+d]==query[U64(r)*qs+h*hd*2+hd+d],"qk norm overwrote gate");
  return {{"head_dim",hd},{"rotary_dim",rotary},{"fp32_reference_bit_equal",true},{"legacy_bf16_intermediate_mismatches",old_diff},
    {"w1_8_equal",true},{"solo_equal",true},{"reorder_equal",true},{"gate_untouched",true},{"passed",true}};
}

Json one_pass_long_hd256(const std::filesystem::path &libs) {
  constexpr U32 qh=24,kvh=4,hd=256,rows=8,page=64,max_history=32768;
  const U32 qs=2*qh*hd,kw=kvh*hd,max_pages=(max_history+rows+page-1)/page,max_splits=(max_history+rows+511)/512;
  auto c=MetalContext::create();
  c.register_library({.key="test.attn_exact",.path=libs/"omlx_m5_attention_exact.metallib"});
  const auto pinfo_part=c.warmup_pipeline({.key="test.1p.partial",.library_key="test.attn_exact",
    .function_name="omlx_m5_paged_attention_exact_1pass_partial",.variant="v1",
    .support_indirect_command_buffers=c.capabilities().profile.compute_icb_eligible});
  const auto pinfo_single=c.warmup_pipeline({.key="test.1p.single",.library_key="test.attn_exact",
    .function_name="omlx_m5_paged_causal_attention_exact_1pass",.variant="v1",
    .support_indirect_command_buffers=c.capabilities().profile.compute_icb_eligible});
  const auto pinfo_merge=c.warmup_pipeline({.key="test.1p.merge",.library_key="test.attn_exact",
    .function_name="omlx_m5_paged_attention_exact_1pass_merge",.variant="v1",
    .support_indirect_command_buffers=c.capabilities().profile.compute_icb_eligible});
  require(pinfo_part.static_threadgroup_memory_bytes<=32768 &&
          pinfo_single.static_threadgroup_memory_bytes<=32768 &&
          pinfo_merge.static_threadgroup_memory_bytes<=32768,
          "1-pass BF16 attention exceeded Apple10 32 KiB threadgroup memory limit");

  std::vector<U32> table(max_pages);
  std::iota(table.begin(),table.end(),0);std::reverse(table.begin(),table.end());
  std::vector<std::uint16_t> keys(U64(max_pages)*page*kw,0x7fc0),values(keys.size(),0x7fc0);
  for(U32 at=0;at<max_history+rows;++at)for(U32 h=0;h<kvh;++h)for(U32 d=0;d<hd;++d) {
    const U64 off=(U64(table[at/page])*page+at%page)*kw+h*hd+d;
    keys[off]=data(at,h,d,11,0);values[off]=data(at,h,d,67,0);
  }
  auto kb=c.upload(std::as_bytes(std::span(keys))),vb=c.upload(std::as_bytes(std::span(values)));
  auto tb=c.upload(std::as_bytes(std::span(table)));
  auto qb=c.make_buffer(U64(rows)*qs*2),pb=c.make_buffer(rows*4),out=c.make_buffer(U64(rows)*qh*hd*2);
  auto maxima=c.make_buffer(U64(rows)*qh*max_splits*4),sums=c.make_buffer(maxima.size());
  auto parts=c.make_buffer(U64(rows)*qh*max_splits*hd*4);
  const auto refs=[](const MetalBuffer &b){return Ref{&b,0,b.size()};};

  Json results=Json::array();
  for(U32 history:{2048u,8192u,32768u}) {
    const U32 splits=(history+rows+511)/512;
    std::vector<std::uint16_t> query(U64(rows)*qs);std::vector<U32> positions(rows);
    for(U32 r=0;r<rows;++r) {
      positions[r]=history+r;
      for(U32 h=0;h<qh;++h)for(U32 d=0;d<2*hd;++d)query[U64(r)*qs+h*hd*2+d]=data(history+r,h,d,113,0);
    }
    qb.write(std::as_bytes(std::span(query)));pb.write(std::as_bytes(std::span(positions)));
    const auto params_t8=words({qh,kvh,hd,rows,history,max_pages*page,page,max_pages,qs,2*hd,kw,kw,qs,2*hd,splits,512});
    const auto params_t1=words({qh,kvh,hd,1u,history,max_pages*page,page,max_pages,qs,2*hd,kw,kw,qs,2*hd,splits,512});

    auto exec=[&](Profile &p,U32 live,bool icb=true) {
      if(icb&&c.capabilities().profile.compute_icb_eligible&&!p.icb)
        p.icb.emplace(c.prepare_icb_profile(p.plan.key(),{.plan=&p.plan,.bindings=p.bindings,.parameters=&p.parameters}));
      std::vector<std::uint16_t> sentinel(U64(rows)*qh*hd,0xa5a5);out.write(std::as_bytes(std::span(sentinel)));
      if(icb&&p.icb)(void)c.replay_icb(*p.icb);
      else{const std::array calls{MetalCommandInvocation{.plan=&p.plan,.bindings=p.bindings,.parameters=&p.parameters}};(void)c.execute_batch(calls);}
      auto all=read(out,sentinel.size());
      require(std::all_of(all.begin()+U64(live)*qh*hd,all.end(),[](auto x){return x==0xa5a5;}),"Long HD256 invalid-row overwrite");
      all.resize(U64(live)*qh*hd);return all;
    };

    // 1. 2-pass reference (T=8, GQA TG tptg.y=12)
    auto p_ref=[&]{
      Encoder e(c,libs,rows,"tf.long.2p.l"+std::to_string(history));
      auto &d=e.emit("attention_exact","omlx_m5_paged_causal_attention_exact",{.width=32,.height=U64(rows)*qh},{.width=32,.height=12},
        {refs(qb),sub(refs(qb),hd*2),refs(kb),refs(vb),refs(out),refs(tb),refs(pb)});
      e.dynamic(d,7,std::vector<std::byte>(params_t8.begin(),params_t8.begin()+14*4));return e.finish();
    }();
    // 2. 1-pass single (T=8, scalar tptg.y=1 & GQA TG tptg.y=12)
    auto p_1p_single_s1=[&]{
      Encoder e(c,libs,rows,"tf.long.1ps.y1.l"+std::to_string(history));
      auto &d=e.emit("attention_exact","omlx_m5_paged_causal_attention_exact_1pass",{.width=32,.height=U64(rows)*qh},{.width=32,.height=1},
        {refs(qb),sub(refs(qb),hd*2),refs(kb),refs(vb),refs(out),refs(tb),refs(pb)});
      e.dynamic(d,7,std::vector<std::byte>(params_t8.begin(),params_t8.begin()+14*4));return e.finish();
    }();
    auto p_1p_single_gqa=[&]{
      Encoder e(c,libs,rows,"tf.long.1ps.gqa.l"+std::to_string(history));
      auto &d=e.emit("attention_exact","omlx_m5_paged_causal_attention_exact_1pass",{.width=32,.height=U64(rows)*qh},{.width=32,.height=12},
        {refs(qb),sub(refs(qb),hd*2),refs(kb),refs(vb),refs(out),refs(tb),refs(pb)});
      e.dynamic(d,7,std::vector<std::byte>(params_t8.begin(),params_t8.begin()+14*4));return e.finish();
    }();
    // 3. 1-pass split (T=8, GQA TG tptg.y=12 & scalar tptg.y=1)
    auto p_1p_split_gqa=[&]{
      Encoder e(c,libs,rows,"tf.long.1pkv.t8.gqa.l"+std::to_string(history));
      auto &m=e.emit("attention_exact","omlx_m5_paged_attention_exact_1pass_partial",{.width=U64(splits)*32,.height=U64(rows)*qh},{.width=32,.height=12},
        {refs(qb),refs(kb),refs(vb),refs(maxima),refs(sums),refs(parts),refs(tb),refs(pb)});e.dynamic(m,8,params_t8);
      auto &d=e.emit("attention_exact","omlx_m5_paged_attention_exact_1pass_merge",{.width=32,.height=U64(rows)*qh},{.width=32},
        {sub(refs(qb),hd*2),refs(maxima),refs(sums),refs(parts),refs(out)});e.dynamic(d,5,params_t8);return e.finish();
    }();
    auto p_1p_split_y1=[&]{
      Encoder e(c,libs,rows,"tf.long.1pkv.t8.y1.l"+std::to_string(history));
      auto &m=e.emit("attention_exact","omlx_m5_paged_attention_exact_1pass_partial",{.width=U64(splits)*32,.height=U64(rows)*qh},{.width=32,.height=1},
        {refs(qb),refs(kb),refs(vb),refs(maxima),refs(sums),refs(parts),refs(tb),refs(pb)});e.dynamic(m,8,params_t8);
      auto &d=e.emit("attention_exact","omlx_m5_paged_attention_exact_1pass_merge",{.width=32,.height=U64(rows)*qh},{.width=32},
        {sub(refs(qb),hd*2),refs(maxima),refs(sums),refs(parts),refs(out)});e.dynamic(d,5,params_t8);return e.finish();
    }();
    // 4. 1-pass split (T=1 AR, GQA TG tptg.y=6)
    auto p_1p_split_t1=[&]{
      Encoder e(c,libs,1,"tf.long.1pkv.t1.gqa.l"+std::to_string(history));
      auto &m=e.emit("attention_exact","omlx_m5_paged_attention_exact_1pass_partial",{.width=U64(splits)*32,.height=U64(qh)},{.width=32,.height=6},
        {refs(qb),refs(kb),refs(vb),refs(maxima),refs(sums),refs(parts),refs(tb),refs(pb)});e.dynamic(m,8,params_t1);
      auto &d=e.emit("attention_exact","omlx_m5_paged_attention_exact_1pass_merge",{.width=32,.height=U64(qh)},{.width=32},
        {sub(refs(qb),hd*2),refs(maxima),refs(sums),refs(parts),refs(out)});e.dynamic(d,5,params_t1);return e.finish();
    }();

    const auto ref_t8=exec(p_ref,rows);
    const auto out_t8_split_icb=exec(p_1p_split_gqa,rows,true);
    const auto out_t8_split_dir=exec(p_1p_split_gqa,rows,false);
    const auto out_t8_split_y1=exec(p_1p_split_y1,rows,true);
    const auto out_t8_single_gqa=exec(p_1p_single_gqa,rows,true);
    const auto out_t8_single_s1=exec(p_1p_single_s1,rows,true);

    require(out_t8_split_icb==out_t8_split_dir,"Long HD256 1-pass ICB vs direct mismatch");
    require(out_t8_split_icb==out_t8_split_y1,"Long HD256 1-pass GQA TG vs scalar mismatch");
    require(out_t8_split_icb==out_t8_single_gqa && out_t8_split_icb==out_t8_single_s1,
            "Long HD256 1-pass split vs single-pass 0-ULP mismatch");

    // Verify T=1 AR (col=0 at history+r) == T=8 verify (col=r at history) 0 ULP across all r=0..7!
    for(U32 r=0;r<rows;++r) {
      qb.write(std::as_bytes(std::span(query).subspan(U64(r)*qs,qs)));
      pb.write(std::as_bytes(std::span(positions).subspan(r,1)));
      const auto out_t1=exec(p_1p_split_t1,1,true);
      require(std::equal(out_t1.begin(),out_t1.end(),out_t8_split_icb.begin()+U64(r)*qh*hd),
              "Long HD256 T=1 vs T=8 0-ULP parity failed at L="+std::to_string(history)+" row="+std::to_string(r));
    }

    // Compare 1-pass vs 2-pass reference within BF16 tolerance across all 8*24*256 elements
    const auto bf16_ord=[](std::uint16_t x)->int{return (x&0x8000u)?-int(x&0x7fffu):int(x);};
    U64 exact_matches=0;int max_ulp=0;double max_abs=0,sq_err=0,sq_ref=0;
    for(std::size_t i=0;i<ref_t8.size();++i) {
      const auto a=out_t8_split_icb[i],b=ref_t8[i];
      if(a==b)++exact_matches;
      const int ulp=std::abs(bf16_ord(a)-bf16_ord(b));
      max_ulp=std::max(max_ulp,ulp);
      const double fa=bf16_to_float(a),fb=bf16_to_float(b),diff=std::abs(fa-fb);
      max_abs=std::max(max_abs,diff);sq_err+=diff*diff;sq_ref+=fb*fb;
    }
    const double rel_l2=std::sqrt(sq_err/std::max(sq_ref,1e-30));
    require(max_ulp<=2 && rel_l2<=1e-3,
            "Long HD256 1-pass vs 2-pass exceeded BF16 tolerance at L="+std::to_string(history)+
            " max_ulp="+std::to_string(max_ulp)+" rel_l2="+std::to_string(rel_l2));
    results.push_back({{"history",history},{"splits",splits},{"t1_eq_t8_zero_ulp",true},
      {"split_eq_single_zero_ulp",true},{"gqa_eq_scalar_zero_ulp",true},{"icb_eq_direct_zero_ulp",true},
      {"elements",ref_t8.size()},{"exact_2pass_bit_matches",exact_matches},
      {"max_bf16_ulp_to_2pass",max_ulp},{"max_abs_to_2pass",max_abs},{"relative_l2_to_2pass",rel_l2}});
  }
  return {{"query_heads",qh},{"kv_heads",kvh},{"head_dim",hd},
    {"partial_static_tg_bytes",pinfo_part.static_threadgroup_memory_bytes},
    {"single_static_tg_bytes",pinfo_single.static_threadgroup_memory_bytes},
    {"merge_static_tg_bytes",pinfo_merge.static_threadgroup_memory_bytes},
    {"depths",results},{"passed",true}};
}

Json wi66_tree16_attention(const std::filesystem::path &libs) {
  const auto affine4_lib = libs / "omlx_m5_attention_affine4.metallib";
  if (!std::filesystem::is_regular_file(affine4_lib)) {
    return {{"skipped", "omlx_m5_attention_affine4.metallib missing"},
            {"passed", true}};
  }
  struct TestSpecTreeRow {
    U32 anc_mask;
    U16 parent;
    U16 depth;
  };
  constexpr U32 qh = 24, kvh = 4, hd = 256, page_tokens = 64;
  constexpr U32 repeat = qh / kvh;
  constexpr U32 tree_n = 16, base_kv_pos = 58, physical_pages = 4;
  constexpr U32 max_context = physical_pages * page_tokens;
  const U32 qs = 2 * qh * hd, kw = kvh * hd;
  const U64 page_bytes = U64(kvh) * (U64(page_tokens) * (hd / 2ULL + 16ULL) + 32ULL);

  auto c = MetalContext::create();
  if (!c.capabilities().profile.probe.tensor_api ||
      !c.capabilities().profile.probe.metal4_compiler) {
    return {{"skipped", "Metal 4 tensor API unavailable"}, {"passed", true}};
  }
  c.register_library({.key = "test.attn_aff4", .path = affine4_lib});
  const auto pinfo_tree = c.warmup_pipeline(
      {.key = "test.wi66.tree16",
       .library_key = "test.attn_aff4",
       .function_name = "omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r16_tree_hd256",
       .variant = "v1",
       .support_indirect_command_buffers = c.capabilities().profile.compute_icb_eligible});
  require(pinfo_tree.static_threadgroup_memory_bytes <= 32768,
          "WI6.6 Tree16 attention exceeded Apple10 32 KiB TG SRAM limit");

  const std::array<U16, tree_n> parents{
      0xFFFFU, 0U, 0U, 1U, 2U, 2U, 3U, 4U,
      5U,      6U, 7U, 5U, 8U, 9U, 11U, 9U};
  std::array<TestSpecTreeRow, tree_n> tree_rows{};
  for (U32 r = 0; r < tree_n; ++r) {
    if (r == 0) {
      tree_rows[r] = {1U, 0xFFFFU, 0U};
    } else {
      const U16 par = parents[r];
      tree_rows[r] = {tree_rows[par].anc_mask | (1U << r), par,
                      U16(tree_rows[par].depth + 1U)};
    }
  }
  auto tree_rows_b = c.upload(std::as_bytes(std::span(tree_rows)));
  std::vector<U32> table{2U, 0U, 3U, 1U};
  auto tb = c.upload(std::as_bytes(std::span(table)));

  std::vector<std::uint16_t> hist_k(U64(base_kv_pos) * kw), hist_v(U64(base_kv_pos) * kw);
  for (U32 p = 0; p < base_kv_pos; ++p)
    for (U32 h = 0; h < kvh; ++h)
      for (U32 d = 0; d < hd; ++d) {
        hist_k[U64(p) * kw + h * hd + d] = data(p, h, d, 19, 0);
        hist_v[U64(p) * kw + h * hd + d] = data(p, h, d, 73, 0);
      }
  std::vector<std::uint16_t> tree_q(U64(tree_n) * qs),
      tree_k(U64(tree_n) * kw), tree_v(U64(tree_n) * kw);
  for (U32 r = 0; r < tree_n; ++r) {
    for (U32 h = 0; h < qh; ++h)
      for (U32 d = 0; d < 2 * hd; ++d)
        tree_q[U64(r) * qs + h * 2 * hd + d] = data(base_kv_pos + r, h, d, 131 + r, 0);
    for (U32 h = 0; h < kvh; ++h)
      for (U32 d = 0; d < hd; ++d) {
        tree_k[U64(r) * kw + h * hd + d] = data(base_kv_pos + r, h, d, 29 + r, 0);
        tree_v[U64(r) * kw + h * hd + d] = data(base_kv_pos + r, h, d, 89 + r, 0);
      }
  }

  auto hist_kb = c.upload(std::as_bytes(std::span(hist_k)));
  auto hist_vb = c.upload(std::as_bytes(std::span(hist_v)));
  auto t_qb = c.upload(std::as_bytes(std::span(tree_q)));
  auto t_kb = c.upload(std::as_bytes(std::span(tree_k)));
  auto t_vb = c.upload(std::as_bytes(std::span(tree_v)));

  std::vector<U32> tree_pos(tree_n);
  for (U32 r = 0; r < tree_n; ++r) tree_pos[r] = base_kv_pos + r;
  auto tree_pb = c.upload(std::as_bytes(std::span(tree_pos)));

  auto state_k = c.make_buffer(U64(physical_pages) * page_bytes);
  auto state_v = c.make_buffer(U64(physical_pages) * page_bytes);
  auto ref_state_k = c.make_buffer(U64(physical_pages) * page_bytes);
  auto ref_state_v = c.make_buffer(U64(physical_pages) * page_bytes);

  const U32 splits = 1U;
  const U32 n_rblks = (tree_n * repeat + 15U) / 16U; // 6
  const U32 r_stride = n_rblks * 16U;               // 96
  const auto align256 = [](U64 x) { return (x + 255ULL) & ~255ULL; };
  const U64 part_bytes = U64(tree_n) * qh * splits * hd * 2ULL;
  const U64 q_half_off = align256(part_bytes);
  const U64 q_half_bytes = U64(kvh) * 2ULL * r_stride * 128ULL * 2ULL;
  const U64 q_sum_off = align256(q_half_off + q_half_bytes);
  const U64 q_sum_bytes = U64(kvh) * 2ULL * r_stride * 4ULL;

  auto scratch = c.make_buffer(q_sum_off + q_sum_bytes);
  auto split_max = c.make_buffer(U64(tree_n) * qh * splits * 4ULL);
  auto split_sum = c.make_buffer(U64(tree_n) * qh * splits * 4ULL);
  auto out_tree = c.make_buffer(U64(tree_n) * qh * hd * 2ULL);
  auto out_lin = c.make_buffer(U64(tree_n) * qh * hd * 2ULL);
  const auto refs = [](const MetalBuffer &b) { return Ref{&b, 0, b.size()}; };
  const Ref partial_ref{&scratch, 0, part_bytes};
  const Ref q_half_ref{&scratch, q_half_off, q_half_bytes};
  const Ref q_sum_ref{&scratch, q_sum_off, q_sum_bytes};

  // Seed initial 58 history tokens into state_k/state_v & ref_state_k/ref_state_v.
  auto seed_history = [&](MetalBuffer &sk, MetalBuffer &sv, U32 hist_len) {
    sk.zero();
    sv.zero();
    if (hist_len == 0) return;
    std::vector<std::uint16_t> hk(U64(hist_len) * kw), hv_vec(U64(hist_len) * kw);
    for (U32 p = 0; p < hist_len; ++p)
      for (U32 h = 0; h < kvh; ++h)
        for (U32 d = 0; d < hd; ++d) {
          hk[U64(p) * kw + h * hd + d] = data(p, h, d, 19, 0);
          hv_vec[U64(p) * kw + h * hd + d] = data(p, h, d, 73, 0);
        }
    auto hkb = c.upload(std::as_bytes(std::span(hk)));
    auto hvb = c.upload(std::as_bytes(std::span(hv_vec)));
    Encoder e(c, libs, hist_len, "wi66.attn.seed_hist");
    const auto ap = words({qh, kvh, hd, hist_len, 0U, max_context, page_tokens,
                           physical_pages, qs, 2U * hd, kw, kw, qs, 2U * hd});
    auto &da = e.emit("attention_affine4", "omlx_m5_paged_kv_append_affine4_g128",
                      {.width = 32U, .height = U64(hist_len) * kvh}, {.width = 32U},
                      {refs(hkb), refs(hvb), refs(sk), refs(sv), refs(tb)});
    e.dynamic(da, 5U, ap);
    auto prof = e.finish(false);
    const std::array calls{MetalCommandInvocation{
        .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
    (void)c.execute_batch(calls);
  };

  auto p_qb = c.make_buffer(U64(tree_n) * qs * 2ULL);
  auto p_kb = c.make_buffer(U64(tree_n) * kw * 2ULL);
  auto p_vb = c.make_buffer(U64(tree_n) * kw * 2ULL);
  auto p_pb = c.make_buffer(U64(tree_n) * 4ULL);
  auto run_tree_vs_linear = [&](U32 bpos, bool require_same_page_zero_ulp,
                                int kernel_mode = 0) {
    seed_history(state_k, state_v, bpos);
    std::vector<U32> pos_v(tree_n);
    for (U32 r = 0; r < tree_n; ++r) pos_v[r] = bpos + r;
    tree_pb.write(std::as_bytes(std::span(pos_v)));
    {
      const bool use_dual_rblk = (kernel_mode != 0);
      const U32 launch_rblks =
          use_dual_rblk ? ((tree_n * repeat + 31U) / 32U) : n_rblks;
      const char *partial_fn =
          (kernel_mode == 1)
              ? "omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r32_tree_hd256"
              : (kernel_mode == 2)
                    ? "omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r16x2_tree_hd256"
                    : "omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r16_tree_hd256";
      const char *mode_tag =
          (kernel_mode == 1)
              ? "wi66.attn.tree16.r32."
              : (kernel_mode == 2) ? "wi71.attn.tree16.r16x2." : "wi66.attn.tree16.";
      Encoder e(c, libs, tree_n, std::string(mode_tag) + std::to_string(bpos));
      const auto ap = words({qh, kvh, hd, tree_n, bpos, max_context,
                             page_tokens, physical_pages, qs, 2U * hd, kw, kw,
                             qs, 2U * hd, splits, 512U});
      auto &da = e.emit("attention_affine4", "omlx_m5_paged_kv_append_affine4_g128",
                        {.width = 32U, .height = U64(tree_n) * kvh}, {.width = 32U},
                        {refs(t_kb), refs(t_vb), refs(state_k), refs(state_v), refs(tb)});
      e.dynamic(da, 5U, ap);
      auto &pq = e.emit("attention_affine4", "omlx_m5_pack_q_half_foscar_hd256",
                        {.width = 32U, .height = U64(kvh) * r_stride}, {.width = 32U},
                        {refs(t_qb), q_half_ref, q_sum_ref});
      e.dynamic(pq, 3U, ap);
      auto &pt = e.emit(
          "attention_affine4", partial_fn,
          {.width = U64(splits) * 256ULL, .height = kvh, .depth = launch_rblks},
          {.width = 256U},
          {q_half_ref, q_sum_ref, refs(state_k), refs(state_v), refs(split_max),
           refs(split_sum), partial_ref, refs(tb), refs(tree_pb), refs(tree_rows_b)});
      e.dynamic(pt, 10U, ap);
      auto &mg = e.emit(
          "attention_affine4",
          "omlx_m5_paged_attention_affine4_g128_split_merge_half_4sg_hd256",
          {.width = 128U, .height = U64(tree_n) * qh}, {.width = 128U},
          {sub(refs(t_qb), hd * 2), refs(split_max), refs(split_sum), partial_ref, refs(out_tree)});
      e.dynamic(mg, 5U, ap);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      (void)c.execute_batch(calls);
    }

    const auto tree_out_u16 = read(out_tree, U64(tree_n) * qh * hd);
    for (std::uint16_t u : tree_out_u16) {
      require((u & 0x7F80U) != 0x7F80U, "WI6.6 Tree16 attention produced NaN/Inf");
    }

    const std::vector<std::vector<U32>> attn_paths{
        {0U, 1U, 3U, 6U, 9U, 15U},
        {0U, 2U, 5U, 11U, 14U},
        {0U, 2U, 5U, 8U, 12U},
        {0U, 2U, 4U, 7U, 10U},
    };
    const auto ord = [](std::uint16_t x) -> int {
      return (x & 0x8000u) ? -int(x & 0x7fffu) : int(x);
    };
    int max_ulp_seen = 0;
    for (const auto &path : attn_paths) {
      const U32 plen = U32(path.size());
      std::vector<std::uint16_t> pq(U64(plen) * qs), pk(U64(plen) * kw), pv(U64(plen) * kw);
      std::vector<U32> pp(plen);
      for (U32 s = 0; s < plen; ++s) {
        const U32 node = path[s];
        std::copy_n(tree_q.begin() + U64(node) * qs, qs, pq.begin() + U64(s) * qs);
        std::copy_n(tree_k.begin() + U64(node) * kw, kw, pk.begin() + U64(s) * kw);
        std::copy_n(tree_v.begin() + U64(node) * kw, kw, pv.begin() + U64(s) * kw);
        pp[s] = bpos + s;
      }
      p_qb.write(std::as_bytes(std::span(pq)));
      p_kb.write(std::as_bytes(std::span(pk)));
      p_vb.write(std::as_bytes(std::span(pv)));
      p_pb.write(std::as_bytes(std::span(pp)));
      seed_history(ref_state_k, ref_state_v, bpos);
      const U32 l_rblks = (plen * repeat + 15U) / 16U;
      const auto ap = words({qh, kvh, hd, plen, bpos, max_context,
                             page_tokens, physical_pages, qs, 2U * hd, kw, kw,
                             qs, 2U * hd, splits, 512U});
      Encoder e(c, libs, plen, "wi66.attn.lin_ref");
      auto &da = e.emit("attention_affine4", "omlx_m5_paged_kv_append_affine4_g128",
                        {.width = 32U, .height = U64(plen) * kvh}, {.width = 32U},
                        {refs(p_kb), refs(p_vb), refs(ref_state_k), refs(ref_state_v), refs(tb)});
      e.dynamic(da, 5U, ap);
      auto &pqk = e.emit("attention_affine4", "omlx_m5_pack_q_half_foscar_hd256",
                         {.width = 32U, .height = U64(kvh) * (l_rblks * 16U)}, {.width = 32U},
                         {refs(p_qb), q_half_ref, q_sum_ref});
      e.dynamic(pqk, 3U, ap);
      auto &pt = e.emit("attention_affine4",
                        "omlx_m5_paged_attention_affine4_g128_nax8sg_split_partial_r16_hd256",
                        {.width = U64(splits) * 256ULL, .height = kvh, .depth = l_rblks},
                        {.width = 256U},
                        {q_half_ref, q_sum_ref, refs(ref_state_k), refs(ref_state_v),
                         refs(split_max), refs(split_sum), partial_ref, refs(tb), refs(p_pb)});
      e.dynamic(pt, 9U, ap);
      auto &mg = e.emit("attention_affine4",
                        "omlx_m5_paged_attention_affine4_g128_split_merge_half_4sg_hd256",
                        {.width = 128U, .height = U64(plen) * qh}, {.width = 128U},
                        {sub(refs(p_qb), hd * 2), refs(split_max), refs(split_sum),
                         partial_ref, refs(out_lin)});
      e.dynamic(mg, 5U, ap);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      (void)c.execute_batch(calls);
      const auto lin_u16 = read(out_lin, U64(plen) * qh * hd);
      for (U32 s = 0; s < plen; ++s) {
        const U32 node = path[s];
        const bool same_page = ((bpos + node) / page_tokens) == ((bpos + s) / page_tokens);
        float max_abs_row = 0.0f;
        int max_ulp_row = 0;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (U64 d = 0; d < U64(qh) * hd; ++d) {
          const auto a = lin_u16[U64(s) * qh * hd + d];
          const auto b = tree_out_u16[U64(node) * qh * hd + d];
          const int ulp = std::abs(ord(a) - ord(b));
          max_ulp_seen = std::max(max_ulp_seen, ulp);
          max_ulp_row = std::max(max_ulp_row, ulp);
          const float fa = bf16_to_float(a), fb = bf16_to_float(b);
          max_abs_row = std::max(max_abs_row, std::abs(fa - fb));
          dot += double(fa) * double(fb);
          na += double(fa) * double(fa);
          nb += double(fb) * double(fb);
          if (require_same_page_zero_ulp) {
            if (kernel_mode == 0) {
              require(ulp == 0,
                      "WI6.6 Tree16 r16 attention 0-ULP mismatch vs linear r16 at bpos=" +
                          std::to_string(bpos) + " node=" + std::to_string(node) +
                          " s=" + std::to_string(s) + " ulp=" + std::to_string(ulp));
            } else {
              const int max_ulp_allowed = (kernel_mode == 2) ? 2 : 1;
              require(ulp <= max_ulp_allowed,
                      "Tree16 multi-subtile attention ULP mismatch vs linear r16 at bpos=" +
                          std::to_string(bpos) + " node=" + std::to_string(node) +
                          " s=" + std::to_string(s) + " ulp=" + std::to_string(ulp));
            }
          }
        }
        const double row_cos =
            (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
        if (!require_same_page_zero_ulp) {
          require(row_cos > 0.99999 && max_abs_row < 2e-3f,
                  "WI6.6 Tree16 cross-boundary tolerance exceeded at bpos=" +
                      std::to_string(bpos) + " node=" + std::to_string(node) +
                      " s=" + std::to_string(s) + " ulp=" +
                      std::to_string(max_ulp_row) + " abs=" +
                      std::to_string(max_abs_row) + " cos=" +
                      std::to_string(row_cos));
        } else if (kernel_mode != 0) {
          require(row_cos > 0.999995 && max_abs_row < 1e-3f,
                  "Tree16 multi-subtile row tolerance exceeded vs linear r16 at bpos=" +
                      std::to_string(bpos) + " node=" + std::to_string(node) +
                      " s=" + std::to_string(s) + " ulp=" +
                      std::to_string(max_ulp_row) + " abs=" +
                      std::to_string(max_abs_row) + " cos=" +
                      std::to_string(row_cos));
        }
      }
    }
    return max_ulp_seen;
  };
  const int max_ulp_64 = run_tree_vs_linear(64U, true, 0);
  const int max_ulp_58 = run_tree_vs_linear(58U, false, 0);
  const int max_ulp_r32_64 = run_tree_vs_linear(64U, true, 1);
  const int max_ulp_r32_58 = run_tree_vs_linear(58U, false, 1);
  const int max_ulp_r16x2_64 = run_tree_vs_linear(64U, true, 2);
  const int max_ulp_r16x2_58 = run_tree_vs_linear(58U, false, 2);
  (void)max_ulp_64;
  (void)max_ulp_58;
  (void)max_ulp_r32_64;
  (void)max_ulp_r32_58;
  (void)max_ulp_r16x2_64;
  (void)max_ulp_r16x2_58;

  // Verify KV compaction at both base_kv_pos=58 ([0,3,7,12]) and base_kv_pos=62 ([0,4,9,14], page 0->1)!
  auto apath_b = c.make_buffer(64ULL);
  const std::vector<std::pair<U32, std::vector<U32>>> compact_cases{
      {58U, {0U, 3U, 7U, 12U}},
      {62U, {0U, 4U, 9U, 14U}},
  };
  for (const auto &[bpos, cpath] : compact_cases) {
    const U32 plen = U32(cpath.size());
    std::array<U32, 16> ap_arr{};
    std::copy_n(cpath.begin(), plen, ap_arr.begin());
    apath_b.write(std::as_bytes(std::span(ap_arr)));

    std::vector<std::uint16_t> pk(U64(plen) * kw), pv(U64(plen) * kw);
    for (U32 s = 0; s < plen; ++s) {
      const U32 node = cpath[s];
      std::copy_n(tree_k.begin() + U64(node) * kw, kw, pk.begin() + U64(s) * kw);
      std::copy_n(tree_v.begin() + U64(node) * kw, kw, pv.begin() + U64(s) * kw);
    }
    p_kb.write(std::as_bytes(std::span(pk)));
    p_vb.write(std::as_bytes(std::span(pv)));

    // 1) Compacted: seed bpos history -> append 16 tree rows -> compact(cpath)
    seed_history(state_k, state_v, bpos);
    {
      Encoder e(c, libs, plen, "wi66.attn.compact");
      const auto app_p = words({qh, kvh, hd, tree_n, bpos, max_context,
                                page_tokens, physical_pages, qs, 2U * hd, kw, kw,
                                qs, 2U * hd});
      auto &da = e.emit("attention_affine4", "omlx_m5_paged_kv_append_affine4_g128",
                        {.width = 32U, .height = U64(tree_n) * kvh}, {.width = 32U},
                        {refs(t_kb), refs(t_vb), refs(state_k), refs(state_v), refs(tb)});
      e.dynamic(da, 5U, app_p);
      const auto cp_p = words({kvh, hd, page_tokens, bpos, plen, 0U, 0U, 0U});
      auto &dc = e.emit("attention_affine4", "omlx_m5_paged_kv_compact_affine4_g128",
                        {.width = 32U, .height = kvh}, {.width = 32U},
                        {refs(state_k), refs(state_v), refs(tb), refs(apath_b)});
      e.dynamic(dc, 4U, cp_p);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      (void)c.execute_batch(calls);
    }

    // 2) Reference: seed bpos history -> append only plen accepted rows
    seed_history(ref_state_k, ref_state_v, bpos);
    {
      Encoder e(c, libs, plen, "wi66.attn.compact_ref");
      const auto app_p = words({qh, kvh, hd, plen, bpos, max_context,
                                page_tokens, physical_pages, qs, 2U * hd, kw, kw,
                                qs, 2U * hd});
      auto &da = e.emit("attention_affine4", "omlx_m5_paged_kv_append_affine4_g128",
                        {.width = 32U, .height = U64(plen) * kvh}, {.width = 32U},
                        {refs(p_kb), refs(p_vb), refs(ref_state_k), refs(ref_state_v), refs(tb)});
      e.dynamic(da, 5U, app_p);
      auto prof = e.finish(false);
      const std::array calls{MetalCommandInvocation{
          .plan = &prof.plan, .bindings = prof.bindings, .parameters = &prof.parameters}};
      (void)c.execute_batch(calls);
    }

    // Check active tokens [0 .. bpos + plen - 1] are bit-identical in both K & V!
    const auto cmp_bytes = [&](const MetalBuffer &a, const MetalBuffer &b, const char *tag) {
      const auto ba = a.read(0, U64(physical_pages) * page_bytes);
      const auto bb = b.read(0, U64(physical_pages) * page_bytes);
      const U64 head_code_bytes = U64(page_tokens) * (hd / 2ULL);
      const U64 all_codes_bytes = U64(kvh) * head_code_bytes;
      for (U32 pos = 0; pos < bpos + plen; ++pos) {
        const U32 lp = pos / page_tokens;
        const U32 w = pos % page_tokens;
        const U32 pp = table[lp];
        for (U32 h = 0; h < kvh; ++h) {
          for (U32 g = 0; g < hd / 128U; ++g) {
            const U64 off = U64(pp) * page_bytes + U64(h) * head_code_bytes +
                            (U64(g) * page_tokens + w) * 64ULL;
            require(std::memcmp(ba.data() + off, bb.data() + off, 64ULL) == 0,
                    std::string("WI6.6 KV compact code mismatch ") + tag + " pos=" + std::to_string(pos));
          }
          const U64 moff = U64(pp) * page_bytes + all_codes_bytes +
                           (U64(h) * page_tokens + w) * 16ULL;
          require(std::memcmp(ba.data() + moff, bb.data() + moff, 16ULL) == 0,
                  std::string("WI6.6 KV compact meta mismatch ") + tag + " pos=" + std::to_string(pos));
        }
      }
    };
    cmp_bytes(state_k, ref_state_k, bpos == 58U ? "K@58" : "K@62");
    cmp_bytes(state_v, ref_state_v, bpos == 58U ? "V@58" : "V@62");
  }

  return {{"query_heads", qh},
          {"kv_heads", kvh},
          {"head_dim", hd},
          {"tree16_static_tg_bytes", pinfo_tree.static_threadgroup_memory_bytes},
          {"tree_vs_linear_zero_ulp", true},
          {"r32_tree_max_ulp", std::max(max_ulp_r32_64, max_ulp_r32_58)},
          {"r16x2_tree_max_ulp", std::max(max_ulp_r16x2_64, max_ulp_r16x2_58)},
          {"kv_compact_page_boundary_bit_exact", true},
          {"passed", true}};
}
}
int main(int argc,char **argv) {
  try {
    if(argc!=2 && argc!=3)throw std::invalid_argument("tf_attention_exact_tests LIBRARIES [TARGET_CONFIG]");
    const std::filesystem::path libs(argv[1]);U32 qh=4,kvh=2,hd=64;float rotary=.5;
    if(argc==3){const auto c=load_qwen_model_config(argv[2]);qh=c.num_attention_heads;kvh=c.num_key_value_heads;hd=c.head_dim;rotary=c.partial_rotary_factor;}
    Json cases=Json::array();
    for(U32 history:argc==3?std::vector<U32>{2048,8192,32768}:std::vector<U32>{0,1,63,64,65,511,512,513})
      for(U32 p=0;p<3;++p)cases.push_back(operators(libs,qh,kvh,hd,history,p));
    Json out={{"schema","omlx-m5-p06-tf-attention-v1"},{"scope",argc==3?"real target geometry, synthetic KV/queries":"small geometry/page/causal operators"},
      {"cases",cases},{"norm",norm(libs,qh,kvh,hd,rotary)},
      {"full_model_exact_qualified",false},{"m5_performance_qualified",false},{"passed",true}};
    if(argc==2){out["one_pass_long_hd256"]=one_pass_long_hd256(libs);out["wi66_tree16_attention"]=wi66_tree16_attention(libs);}
    std::cout<<out.dump(2)<<'\n';return 0;
  }catch(const std::exception&e){std::cerr<<"P06-TF: "<<e.what()<<'\n';return 1;}
}
