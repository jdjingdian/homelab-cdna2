p = "/home/magicdian/start-qwen4-160w.sh"
s = open(p).read()
s = s.replace("UNION_BUILD=${UNION_BUILD:-1}",
              """UNION_BUILD=${UNION_BUILD:-1}
GDN_TUNE=${GDN_TUNE:-1}
GDN_AITER_PREP=${GDN_AITER_PREP:-1}
GDN_AITER_AUTOTUNE=${GDN_AITER_AUTOTUNE:-1}""", 1)
s = s.replace("  QWEN4_HC_FAST=$FAST",
              """  QWEN4_HC_FAST=$FAST \\
  VLLM_GDN_TUNE=$GDN_TUNE \\
  VLLM_GDN_AITER_PREP=$GDN_AITER_PREP \\
  GATED_DELTA_RULE_TRITON_AUTOTUNE=$GDN_AITER_AUTOTUNE""", 1)
s = s.replace('echo "FAST=$FAST PROF=$PROF UNION_BUILD=$UNION_BUILD LOG=$LOGF"',
              'echo "FAST=$FAST PROF=$PROF UNION_BUILD=$UNION_BUILD '
              'GDN_TUNE=$GDN_TUNE GDN_AITER_PREP=$GDN_AITER_PREP '
              'GDN_AITER_AUTOTUNE=$GDN_AITER_AUTOTUNE LOG=$LOGF"', 1)
open(p, "w").write(s)
print("ok")
