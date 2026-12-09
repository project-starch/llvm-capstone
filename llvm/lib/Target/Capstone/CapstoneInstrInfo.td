//===-- CapstoneInstrInfo.td - Target Description for Capstone --*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the Capstone instructions in TableGen format.
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Standard RISCV-inherited DAG Nodes.
//===----------------------------------------------------------------------===//

class RVSDNode<string opcode, SDTypeProfile type_profile,
               list<SDNodeProperty> properties = []>
    : SDNode<"CapstoneISD::" # opcode, type_profile, properties> {
  bit HasPassthruOp = false;
  bit HasMaskOp = false;
  let TSFlags{0} = HasPassthruOp;
  let TSFlags{1} = HasMaskOp;
}

// Target-independent type requirements, but with target-specific formats.
def SDT_CallSeqStart : SDCallSeqStart<[SDTCisVT<0, i32>,
                                       SDTCisVT<1, i32>]>;
def SDT_CallSeqEnd   : SDCallSeqEnd<[SDTCisVT<0, i32>,
                                     SDTCisVT<1, i32>]>;

// Target-dependent type requirements.
def SDT_CapstoneCall     : SDTypeProfile<0, -1, [SDTCisVT<0, CLenVT>]>;
def SDT_CapstoneSelectCC : SDTypeProfile<1, 5, [SDTCisSameAs<1, 2>,
                                             SDTCisVT<3, OtherVT>,
                                             SDTCisSameAs<0, 4>,
                                             SDTCisSameAs<4, 5>]>;
def SDT_CapstoneBrCC : SDTypeProfile<0, 4, [SDTCisSameAs<0, 1>,
                                         SDTCisVT<2, OtherVT>,
                                         SDTCisVT<3, OtherVT>]>;
def SDT_CapstoneIntUnaryOpW : SDTypeProfile<1, 1, [
  SDTCisSameAs<0, 1>, SDTCisVT<0, i64>
]>;
def SDT_CapstoneIntBinOpW : SDTypeProfile<1, 2, [
  SDTCisSameAs<0, 1>, SDTCisSameAs<0, 2>, SDTCisVT<0, i64>
]>;
def SDT_CapstoneIntShiftDOpW : SDTypeProfile<1, 3, [
  SDTCisSameAs<0, 1>, SDTCisSameAs<0, 2>, SDTCisVT<0, i64>, SDTCisVT<3, i64>
]>;

// Target-independent nodes, but with target-specific formats.
def callseq_start : SDNode<"ISD::CALLSEQ_START", SDT_CallSeqStart,
                           [SDNPHasChain, SDNPOutGlue]>;
def callseq_end   : SDNode<"ISD::CALLSEQ_END", SDT_CallSeqEnd,
                           [SDNPHasChain, SDNPOptInGlue, SDNPOutGlue]>;

def capstone_call      : RVSDNode<"CALL", SDT_CapstoneCall,
                               [SDNPHasChain, SDNPOptInGlue, SDNPOutGlue,
                                SDNPVariadic]>;
def capstone_tail      : RVSDNode<"TAIL", SDT_CapstoneCall,
                               [SDNPHasChain, SDNPOptInGlue, SDNPOutGlue,
                                SDNPVariadic]>;

// Software guarded calls for large code model
def capstone_sw_guarded_call : RVSDNode<"SW_GUARDED_CALL", SDT_CapstoneCall,
                                     [SDNPHasChain, SDNPOptInGlue, SDNPOutGlue,
                                      SDNPVariadic]>;
def capstone_sw_guarded_tail : RVSDNode<"SW_GUARDED_TAIL", SDT_CapstoneCall,
                                     [SDNPHasChain, SDNPOptInGlue, SDNPOutGlue,
                                      SDNPVariadic]>;

def capstone_ret_glue  : RVSDNode<"RET_GLUE", SDTNone,
                               [SDNPHasChain, SDNPOptInGlue, SDNPVariadic]>;
def capstone_sret_glue : RVSDNode<"SRET_GLUE", SDTNone,
                               [SDNPHasChain, SDNPOptInGlue]>;
def capstone_mret_glue : RVSDNode<"MRET_GLUE", SDTNone,
                               [SDNPHasChain, SDNPOptInGlue]>;
def capstone_mnret_glue : RVSDNode<"MNRET_GLUE", SDTNone,
                                [SDNPHasChain, SDNPOptInGlue]>;
def capstone_mileaveret_glue : RVSDNode<"QC_C_MILEAVERET_GLUE", SDTNone,
                                     [SDNPHasChain, SDNPOptInGlue]>;

// Select with condition operator - This selects between a true value and
// a false value (ops #3 and #4) based on the boolean result of comparing
// the lhs and rhs (ops #0 and #1) of a conditional expression with the
// condition code in op #2, a XLenVT constant from the ISD::CondCode enum.
// The lhs and rhs are XLenVT integers. The true and false values can be
// integer or floating point.
def capstone_selectcc  : RVSDNode<"SELECT_CC", SDT_CapstoneSelectCC>;
def capstone_brcc      : RVSDNode<"BR_CC", SDT_CapstoneBrCC,
                               [SDNPHasChain]>;

// Software guarded BRIND node. Operand is the target address.
def capstone_sw_guarded_brind : RVSDNode<"SW_GUARDED_BRIND",
                                      SDTBrind, [SDNPHasChain]>;

// RV64I shifts, directly matching the semantics of the named Capstone
// instructions.
def capstone_sllw      : RVSDNode<"SLLW", SDT_CapstoneIntBinOpW>;
def capstone_sraw      : RVSDNode<"SRAW", SDT_CapstoneIntBinOpW>;
def capstone_srlw      : RVSDNode<"SRLW", SDT_CapstoneIntBinOpW>;

// Reads value of CSR. The first operand is the address of the required CSR.
// The result is the read value.
def capstone_read_csr  : RVSDNode<"READ_CSR",
                               SDTypeProfile<1, 1, [SDTCisInt<0>,
                                                    SDTCisInt<1>]>,
                               [SDNPHasChain]>;
// Write value to CSR. The first operand is the address of the required CSR,
// the second is the value to write.
def capstone_write_csr : RVSDNode<"WRITE_CSR",
                               SDTypeProfile<0, 2, [SDTCisInt<0>,
                                                    SDTCisInt<1>]>,
                               [SDNPHasChain]>;

// Read and write value of CSR. The first operand is the address of the
// required CSR, the second is the value to write, and the result is the
// read value (before modification).
def capstone_swap_csr  : RVSDNode<"SWAP_CSR",
                               SDTypeProfile<1, 2, [SDTCisInt<0>,
                                                    SDTCisInt<1>,
                                                    SDTCisInt<2>]>,
                               [SDNPHasChain]>;

// Clear bits of CSR. The first operand is the address of the required CSR,
// the second is the bitmask of cleared bits.
def capstone_clear_csr  : RVSDNode<"CLEAR_CSR",
                               SDTypeProfile<0, 2, [SDTCisInt<0>,
                                                    SDTCisInt<1>]>,
                               [SDNPHasChain]>;

// Set bits of CSR. The first operand is the address of the required CSR,
// the second is the bitmask of bits to set.
def capstone_set_csr  : RVSDNode<"SET_CSR",
                               SDTypeProfile<0, 2, [SDTCisInt<0>,
                                                    SDTCisInt<1>]>,
                               [SDNPHasChain]>;

// A read of the 64-bit counter CSR on a 32-bit target (returns (Lo, Hi)).
// It takes a chain operand and another two target constant operands (the
// CSR numbers of the low and high parts of the counter).
def capstone_read_counter_wide : RVSDNode<"READ_COUNTER_WIDE",
                                       SDTypeProfile<2, 2, [SDTCisVT<0, i32>,
                                                            SDTCisVT<1, i32>,
                                                            SDTCisInt<2>,
                                                            SDTCisInt<3>]>,
                                       [SDNPHasChain, SDNPSideEffect]>;

// Add the Lo 12 bits from an address. Selected to ADDI.
def capstone_add_lo : RVSDNode<"ADD_LO", SDTIntBinOp>;

// Get the Hi 20 bits from an address. Selected to LUI.
def capstone_hi : RVSDNode<"HI", SDTIntUnaryOp>;

// Represents an AUIPC+ADDI pair. Selected to PseudoLLA.
def capstone_lla : RVSDNode<"LLA", SDTIntUnaryOp>;

// Selected as PseudoAddTPRel. Used to emit a TP-relative relocation.
def capstone_add_tprel : RVSDNode<"ADD_TPREL",
                               SDTypeProfile<1, 3, [SDTCisSameAs<0, 1>,
                                                    SDTCisSameAs<0, 2>,
                                                    SDTCisSameAs<0, 3>,
                                                    SDTCisInt<0>]>>;

// To avoid stack clash, allocation is performed by block and each block is
// probed.
def capstone_probed_alloca : RVSDNode<"PROBED_ALLOCA",
                                   SDTypeProfile<0, 1, [SDTCisPtrTy<0>]>,
                                   [SDNPHasChain, SDNPMayStore]>;


defvar GPRPairVT = untyped;

/// Turn a pair of `i<xlen>`s into an even-odd register pair (`untyped`).
/// - Output: `untyped` even-odd register pair
/// - Input 0: `i<xlen>` low-order bits, for even register.
/// - Input 1: `i<xlen>` high-order bits, for odd register.
def capstone_build_gpr_pair : RVSDNode<"BuildGPRPair",
                                    SDTypeProfile<1, 2, [SDTCisVT<0, GPRPairVT>,
                                                         SDTCisVT<1, XLenVT>,
                                                         SDTCisVT<2, XLenVT>]>>;

/// Turn an even-odd register pair (`untyped`) into a pair of `i<xlen>`s.
/// - Output 0: `i<xlen>` low-order bits, from even register.
/// - Output 1: `i<xlen>` high-order bits, from odd register.
/// - Input: `untyped` even-odd register pair
def capstone_split_gpr_pair : RVSDNode<"SplitGPRPair",
                                    SDTypeProfile<2, 1, [SDTCisVT<0, XLenVT>,
                                                         SDTCisVT<1, XLenVT>,
                                                         SDTCisVT<2, GPRPairVT>]>>;

//===----------------------------------------------------------------------===//
// New, Capstone-specific DAG nodes
//===----------------------------------------------------------------------===//

/// Name in quotes "CapstoneISD::CIncOffset"
/// must match what getTargetNodeName returns.
/// Profile types: 1 result, 2 operands.
/// Result and base are capabilities; the offset is a plain XLen integer.
/// That is the whole point of c128: neither operand has to be guessed at.
def capstone_cincoffset : RVSDNode<"CIncOffset",
                                   SDTypeProfile<1, 2, [SDTCisVT<0, c128>,
                                                        SDTCisVT<1, c128>,
                                                        SDTCisVT<2, i64>]>>;

def capstone_lga : SDNode<"CapstoneISD::LGA",
                          SDTypeProfile<1, 1,
                                        // Result (Pointer)
                                        [SDTCisVT<0, c128>,
                                        // Operand (TargetAddr)
                                        SDTCisVT<1, i64>]>>;
                                                     
//===----------------------------------------------------------------------===//
// Operand and SDNode transformation definitions.
//===----------------------------------------------------------------------===//

class ImmXLenAsmOperand<string prefix, string suffix = ""> : AsmOperandClass {
  let Name = prefix # "ImmXLen" # suffix;
  let RenderMethod = "addImmOperands";
  let DiagnosticType = !strconcat("Invalid", Name);
}

class ImmAsmOperand<string prefix, int width, string suffix> : AsmOperandClass {
  let Name = prefix # "Imm" # width # suffix;
  let RenderMethod = "addImmOperands";
  let DiagnosticType = !strconcat("Invalid", Name);
}

def ImmZeroAsmOperand : AsmOperandClass {
  let Name = "ImmZero";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = !strconcat("Invalid", Name);
  let DiagnosticString = "immediate must be zero";
}

// A parse method for (${gpr}) or 0(${gpr}), where the 0 is be silently ignored.
def ZeroOffsetMemOpOperand : AsmOperandClass {
  let Name = "ZeroOffsetMemOpOperand";
  let RenderMethod = "addRegOperands";
  let PredicateMethod = "isGPR";
  let ParserMethod = "parseZeroOffsetMemOp";
}

class MemOperand<RegisterClass regClass> : RegisterOperand<regClass>{
  let OperandType = "OPERAND_MEMORY";
}

def GPRMemZeroOffset : MemOperand<GPR> {
  let ParserMatchClass = ZeroOffsetMemOpOperand;
  let PrintMethod = "printZeroOffsetMemOp";
}

def GPRMem : MemOperand<GPR>;
// A capability used as a memory base.
def GPCRMem : MemOperand<GPCR>;

// Atomic capability addresses have the same assembly syntax as integer bases.
// Codegen-only forms retain the capability register through allocation.
def GPCRMemZeroOffset : MemOperand<GPCR> {
  let PrintMethod = "printZeroOffsetMemOp";
}

def SPMem : MemOperand<SP>;

def GPRCMem : MemOperand<GPRC>;
// Capability bases of the 16-bit loads and stores (cap-base-rvc).
def GPCRCMem : MemOperand<GPCRC>;
def GPCRSPMem : MemOperand<GPCRSP>;

class SImmAsmOperand<int width, string suffix = "">
    : ImmAsmOperand<"S", width, suffix> {
}

class UImmAsmOperand<int width, string suffix = "">
    : ImmAsmOperand<"U", width, suffix> {
}

class BareSImmNLsb0AsmOperand<int width>
    : ImmAsmOperand<"BareS", width, "Lsb0"> {
  let PredicateMethod = "isBareSimmNLsb0<" # width # ">";
}

class CapstoneOp<ValueType vt = XLenVT> : Operand<vt> {
  let OperandNamespace = "CapstoneOp";
}

class CapstoneUImmOp<int bitsNum> : CapstoneOp {
  let ParserMatchClass = UImmAsmOperand<bitsNum>;
  let EncoderMethod = "getImmOpValue";
  let DecoderMethod = "decodeUImmOperand<" # bitsNum # ">";
  let OperandType = "OPERAND_UIMM" # bitsNum;
  let MCOperandPredicate = [{
    int64_t Imm;
    if (!MCOp.evaluateAsConstantImm(Imm))
      return false;
    return isUInt<}]# bitsNum #[{>(Imm);
  }];
}

class CapstoneUImmLeafOp<int bitsNum> :
  CapstoneUImmOp<bitsNum>, ImmLeaf<XLenVT, "return isUInt<" # bitsNum # ">(Imm);">;

class CapstoneSImmOp<int bitsNum> : CapstoneOp {
  let ParserMatchClass = SImmAsmOperand<bitsNum>;
  let EncoderMethod = "getImmOpValue";
  let DecoderMethod = "decodeSImmOperand<" # bitsNum # ">";
  let OperandType = "OPERAND_SIMM" # bitsNum;
  let MCOperandPredicate = [{
    int64_t Imm;
    if (!MCOp.evaluateAsConstantImm(Imm))
      return false;
    return isInt<}] # bitsNum # [{>(Imm);
  }];
}

class CapstoneSImmLeafOp<int bitsNum> :
  CapstoneSImmOp<bitsNum>, ImmLeaf<XLenVT, "return isInt<" # bitsNum # ">(Imm);">;

def FenceArg : AsmOperandClass {
  let Name = "FenceArg";
  let RenderMethod = "addFenceArgOperands";
  let ParserMethod = "parseFenceArg";
}

def fencearg : CapstoneOp {
  let ParserMatchClass = FenceArg;
  let PrintMethod = "printFenceArg";
  let DecoderMethod = "decodeUImmOperand<4>";
  let OperandType = "OPERAND_UIMM4";
}

def UImmLog2XLenAsmOperand : AsmOperandClass {
  let Name = "UImmLog2XLen";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidUImmLog2XLen";
}

def uimmlog2xlen : CapstoneOp, ImmLeaf<XLenVT, [{
  if (Subtarget->is64Bit())
    return isUInt<6>(Imm);
  return isUInt<5>(Imm);
}]> {
  let ParserMatchClass = UImmLog2XLenAsmOperand;
  let DecoderMethod = "decodeUImmLog2XLenOperand";
  let MCOperandPredicate = [{
    int64_t Imm;
    if (!MCOp.evaluateAsConstantImm(Imm))
      return false;
    if (STI.getTargetTriple().isArch64Bit())
      return isUInt<6>(Imm);
    return isUInt<5>(Imm);
  }];
  let OperandType = "OPERAND_UIMMLOG2XLEN";
}

def InsnDirectiveOpcode : AsmOperandClass {
  let Name = "InsnDirectiveOpcode";
  let ParserMethod = "parseInsnDirectiveOpcode";
  let RenderMethod = "addImmOperands";
  let PredicateMethod = "isImm";
}

def uimm1 : CapstoneUImmLeafOp<1>;
def uimm2 : CapstoneUImmLeafOp<2>;
def uimm3 : CapstoneUImmLeafOp<3>;
def uimm4 : CapstoneUImmLeafOp<4>;
def uimm5 : CapstoneUImmLeafOp<5>;
def uimm6 : CapstoneUImmLeafOp<6>;
def uimm7_opcode : CapstoneUImmOp<7> {
  let ParserMatchClass = InsnDirectiveOpcode;
}
def uimm7 : CapstoneUImmLeafOp<7>;
def uimm8 : CapstoneUImmOp<8>;
def uimm16 : CapstoneUImmOp<16>;
def uimm32 : CapstoneUImmOp<32>;
def uimm48 : CapstoneUImmOp<48>;
def uimm64 : CapstoneUImmOp<64>;
def simm12 : CapstoneSImmLeafOp<12> {
  let MCOperandPredicate = [{
    int64_t Imm;
    if (MCOp.evaluateAsConstantImm(Imm))
      return isInt<12>(Imm);
    return MCOp.isBareSymbolRef();
  }];
}

//===----------------------------------------------------------------------===//
// Capstone-specific instruction formats

// Operand of type i64. This is critical because XLenVT=i128,
// and C++ SelectionDAG returns offsets as i64.
def simm12_i64_op : CapstoneOp<i64>, ImmLeaf<i64, [{ return isInt<12>(Imm); }]> {
  let ParserMatchClass = SImmAsmOperand<12>;
  let EncoderMethod = "getImmOpValue";
  let DecoderMethod = "decodeSImmOperand<12>";
  let OperandType = "OPERAND_SIMM12";

  let MCOperandPredicate = [{
    int64_t Imm;
    // Checking if the operand is a constant
    if (MCOp.evaluateAsConstantImm(Imm))
      return isInt<12>(Imm); // Fits in 12-bit signed immediate?
    // Allow bare symbol references
    return MCOp.isBareSymbolRef();
  }];
}

// We need it it the intrinsics (like LCC-intrinsics)
def uimm5_i64 : CapstoneOp<i64>, ImmLeaf<i64, [{return isUInt<5>(Imm);}]> {
  let ParserMatchClass = UImmAsmOperand<5>;
  let EncoderMethod = "getImmOpValue";
  let DecoderMethod = "decodeUImmOperand<5>";
  let OperandType = "OPERAND_UIMM5";
  let MCOperandPredicate = [{
    int64_t Imm;
    if (MCOp.evaluateAsConstantImm(Imm))
      return isUInt<5>(Imm);
    return MCOp.isBareSymbolRef();
  }];
}

//===----------------------------------------------------------------------===//

// A 12-bit signed immediate which cannot fit in 6-bit signed immediate,
// but even negative value fit in 12-bit.
def simm12_no6 : ImmLeaf<XLenVT, [{
  return isInt<12>(Imm) && !isInt<6>(Imm) && isInt<12>(-Imm);}]>;

class BareSImm13Lsb0MaybeSym : Operand<OtherVT> {
  let MCOperandPredicate = [{
    int64_t Imm;
    if (MCOp.evaluateAsConstantImm(Imm))
      return isShiftedInt<12, 1>(Imm);
    return MCOp.isBareSymbolRef();
  }];
}

// A 13-bit signed immediate where the least significant bit is zero. The ImmLeaf
// is needed so that the CompressInstEmitter can correctly add checks for the
// compress patterns that involve instructions that use this operand. Similar to
// bare_simm9_lsb0 in CapstoneInstrInfoC.td.
def bare_simm13_lsb0 : BareSImm13Lsb0MaybeSym,
                       ImmLeaf<XLenVT, [{return isShiftedInt<12, 1>(Imm);}]> {
  let ParserMatchClass = BareSImmNLsb0AsmOperand<13>;
  let PrintMethod = "printBranchOperand";
  let EncoderMethod = "getImmOpValueAsrN<1>";
  let DecoderMethod = "decodeSImmOperandAndLslN<13, 1>";
  let OperandType = "OPERAND_PCREL";
}

// We need this (sort of) duplicate definition since adding ImmLeaf to
// bare_simm13_lsb0 above makes it not sit well with codegen patterns where it
// is used to match with a basic block (eg. BccPat<>).
def bare_simm13_lsb0_bb : BareSImm13Lsb0MaybeSym;

class UImm20OperandMaybeSym : CapstoneUImmOp<20> {
  let MCOperandPredicate = [{
    int64_t Imm;
    if (MCOp.evaluateAsConstantImm(Imm))
      return isUInt<20>(Imm);
    return MCOp.isBareSymbolRef();
  }];
}

def uimm20_lui : UImm20OperandMaybeSym {
  let ParserMatchClass = UImmAsmOperand<20, "LUI">;
}
def uimm20_auipc : UImm20OperandMaybeSym {
  let ParserMatchClass = UImmAsmOperand<20, "AUIPC">;
}

def uimm20 : CapstoneUImmOp<20>;

def Simm21Lsb0JALAsmOperand : BareSImmNLsb0AsmOperand<21> {
  let ParserMethod = "parseJALOffset";
}

// A 21-bit signed immediate where the least significant bit is zero.
def simm21_lsb0_jal : Operand<OtherVT>,
                      ImmLeaf<XLenVT, [{return isShiftedInt<20, 1>(Imm);}]>  {
  let ParserMatchClass = Simm21Lsb0JALAsmOperand;
  let PrintMethod = "printBranchOperand";
  let EncoderMethod = "getImmOpValueAsrN<1>";
  let DecoderMethod = "decodeSImmOperandAndLslN<21, 1>";
  let MCOperandPredicate = [{
    int64_t Imm;
    if (MCOp.evaluateAsConstantImm(Imm))
      return isShiftedInt<20, 1>(Imm);
    return MCOp.isBareSymbolRef();
  }];
  let OperandType = "OPERAND_PCREL";
}

def BareSymbol : AsmOperandClass {
  let Name = "BareSymbol";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidBareSymbol";
  let DiagnosticString = "operand must be a bare symbol name";
  let ParserMethod = "parseBareSymbol";
}

// A bare symbol.
def bare_symbol : Operand<XLenVT> {
  let ParserMatchClass = BareSymbol;
}

def CallSymbol : AsmOperandClass {
  let Name = "CallSymbol";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidCallSymbol";
  let DiagnosticString = "operand must be a bare symbol name";
  let ParserMethod = "parseCallSymbol";
}

// A bare symbol used in call/tail only.
def call_symbol : Operand<XLenVT> {
  let ParserMatchClass = CallSymbol;
}

def PseudoJumpSymbol : AsmOperandClass {
  let Name = "PseudoJumpSymbol";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidPseudoJumpSymbol";
  let DiagnosticString = "operand must be a valid jump target";
  let ParserMethod = "parsePseudoJumpSymbol";
}

// A bare symbol used for pseudo jumps only.
def pseudo_jump_symbol : Operand<XLenVT> {
  let ParserMatchClass = PseudoJumpSymbol;
}

def TPRelAddSymbol : AsmOperandClass {
  let Name = "TPRelAddSymbol";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidTPRelAddSymbol";
  let DiagnosticString = "operand must be a symbol with %tprel_add specifier";
  let ParserMethod = "parseOperandWithSpecifier";
}

// A bare symbol with the %tprel_add variant.
def tprel_add_symbol : Operand<XLenVT> {
  let ParserMatchClass = TPRelAddSymbol;
}

def GPSCCSymbol : AsmOperandClass {
  let Name = "GPSCCSymbol";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidGPSCCSymbol";
  let DiagnosticString = "operand must be a symbol with %gp_scc specifier";
  let ParserMethod = "parseOperandWithSpecifier";
}

// A bare symbol with the %gp_scc variant: the label of the auipc whose result
// this scc consumes (R_Capstone_GP_SCC, -capstone-mark-gp-relaxable).
def gp_scc_symbol : Operand<XLenVT> {
  let ParserMatchClass = GPSCCSymbol;
}

def CSRSystemRegister : AsmOperandClass {
  let Name = "CSRSystemRegister";
  let ParserMethod = "parseCSRSystemRegister";
  let DiagnosticType = "InvalidCSRSystemRegister";
}

def csr_sysreg : CapstoneOp, TImmLeaf<XLenVT, "return isUInt<12>(Imm);"> {
  let ParserMatchClass = CSRSystemRegister;
  let PrintMethod = "printCSRSystemRegister";
  let DecoderMethod = "decodeUImmOperand<12>";
  let OperandType = "OPERAND_UIMM12";
}

// A parameterized register class alternative to i32imm/i64imm from Target.td.
def ixlenimm : Operand<XLenVT>;

// Condition code used by select and short forward branch pseudos.
def cond_code : CapstoneOp {
  let OperandType = "OPERAND_COND_CODE";
}

def ixlenimm_li : Operand<XLenVT> {
  let ParserMatchClass = ImmXLenAsmOperand<"", "LI">;
}

// Accepts subset of LI operands, used by LAImm and LLAImm
def ixlenimm_li_restricted : Operand<XLenVT> {
  let ParserMatchClass = ImmXLenAsmOperand<"", "LI_Restricted">;
}

// Standalone (codegen-only) immleaf patterns.

// A 12-bit signed immediate plus one where the imm range will be -2047~2048.
def simm12_plus1 : ImmLeaf<XLenVT,
  [{return (isInt<12>(Imm) && Imm != -2048) || Imm == 2048;}]>;

// A 6-bit constant greater than 32.
def uimm6gt32 : ImmLeaf<XLenVT, [{
  return isUInt<6>(Imm) && Imm > 32;
}]>;

// Addressing modes.
def AddrRegImm : ComplexPattern<iPTR, 2, "SelectAddrRegImm">;

class AddrRegRegScale<int N>
    : ComplexPattern<iPTR, 3, "SelectAddrRegRegScale<"#N#">">;
class AddrRegZextRegScale<int N>
    : ComplexPattern<i64, 3, "SelectAddrRegZextRegScale<"#N#", 32>",
                     [], [], 10>;

// Return the negation of an immediate value.
def NegImm : SDNodeXForm<imm, [{
  return CurDAG->getSignedTargetConstant(-N->getSExtValue(), SDLoc(N),
                                         N->getValueType(0));
}]>;
def GINegImm : GICustomOperandRenderer<"renderNegImm">,
  GISDNodeXFormEquiv<NegImm>;

// Return an immediate value minus 32.
def ImmSub32 : SDNodeXForm<imm, [{
  return CurDAG->getSignedTargetConstant(N->getSExtValue() - 32, SDLoc(N),
                                         N->getValueType(0));
}]>;

// Return an immediate subtracted from XLen.
def ImmSubFromXLen : SDNodeXForm<imm, [{
  uint64_t XLen = Subtarget->getXLen();
  return CurDAG->getTargetConstant(XLen - N->getZExtValue(), SDLoc(N),
                                   N->getValueType(0));
}]>;
def GIImmSubFromXLen : GICustomOperandRenderer<"renderImmSubFromXLen">,
  GISDNodeXFormEquiv<ImmSubFromXLen>;

// Return an immediate subtracted from 32.
def ImmSubFrom32 : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(32 - N->getZExtValue(), SDLoc(N),
                                   N->getValueType(0));
}]>;
def GIImmSubFrom32 : GICustomOperandRenderer<"renderImmSubFrom32">,
  GISDNodeXFormEquiv<ImmSubFrom32>;

// Check if (add r, imm) can be optimized to (ADDI (ADDI r, imm0), imm1),
// in which imm = imm0 + imm1 and both imm0 and imm1 are simm12. We make imm0
// as large as possible and imm1 as small as possible so that we might be able
// to use c.addi for the small immediate.
def AddiPair : ImmLeaf<XLenVT, [{
  // The immediate operand must be in range [-4096,-2049] or [2048,4094].
  return (-4096 <= Imm && Imm <= -2049) || (2048 <= Imm && Imm <= 4094);
}]>;

// Return imm - (imm < 0 ? -2048 : 2047).
def AddiPairImmSmall : SDNodeXForm<imm, [{
  int64_t Imm = N->getSExtValue();
  int64_t Adj = N->getSExtValue() < 0 ? -2048 : 2047;
  return CurDAG->getSignedTargetConstant(Imm - Adj, SDLoc(N),
                                         N->getValueType(0));
}]>;
def GIAddiPairImmSmall : GICustomOperandRenderer<"renderAddiPairImmSmall">,
                         GISDNodeXFormEquiv<AddiPairImmSmall>;

// Return -2048 if immediate is negative or 2047 if positive. These are the
// largest simm12 values.
def AddiPairImmLarge : SDNodeXForm<imm, [{
  int64_t Imm = N->getSExtValue() < 0 ? -2048 : 2047;
  return CurDAG->getSignedTargetConstant(Imm, SDLoc(N), N->getValueType(0));
}]>;
def GIAddiPairImmLarge : GICustomOperandRenderer<"renderAddiPairImmLarge">,
                         GISDNodeXFormEquiv<AddiPairImmLarge>;

def TrailingZeros : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(llvm::countr_zero(N->getZExtValue()),
                                   SDLoc(N), N->getValueType(0));
}]>;
def GITrailingZeros : GICustomOperandRenderer<"renderTrailingZeros">,
  GISDNodeXFormEquiv<TrailingZeros>;

def XLenSubTrailingOnes : SDNodeXForm<imm, [{
  uint64_t XLen = Subtarget->getXLen();
  uint64_t TrailingOnes = llvm::countr_one(N->getZExtValue());
  return CurDAG->getTargetConstant(XLen - TrailingOnes, SDLoc(N),
                                   N->getValueType(0));
}]>;
def GIXLenSubTrailingOnes : GICustomOperandRenderer<"renderXLenSubTrailingOnes">,
  GISDNodeXFormEquiv<XLenSubTrailingOnes>;

// Checks if this mask is a non-empty sequence of ones starting at the
// most/least significant bit with the remainder zero and exceeds simm32/simm12.
def LeadingOnesMask : ImmLeaf<XLenVT, [{
  return !isInt<32>(Imm) && isMask_64(~Imm);
}], TrailingZeros>;

def TrailingOnesMask : IntImmLeaf<XLenVT, [{
  // This is the APInt form of an immediate predicate, which TableGen leaves
  // unguarded on purpose: taking an APInt is how a predicate declares that it
  // handles arbitrary widths. This body does not -- both accessors below assert
  // on a constant that does not fit 64 bits, and on Capstone a constant can be
  // capability-width. Such a value is never a trailing-ones mask this pattern
  // can build, so bail before asking for a value that does not exist.
  if (Imm.getActiveBits() > 64 || Imm.getSignificantBits() > 64)
    return false;
  return !isInt<12>(Imm.getSExtValue()) && isMask_64(Imm.getZExtValue());
}], XLenSubTrailingOnes>;

// Similar to LeadingOnesMask, but only consider leading ones in the lower 32
// bits.
def LeadingOnesWMask : ImmLeaf<XLenVT, [{
  // If the value is a uint32 but not an int32, it must have bit 31 set and
  // bits 63:32 cleared. After that we're looking for a shifted mask but not
  // an all ones mask.
  return !isInt<32>(Imm) && isUInt<32>(Imm) && isShiftedMask_64(Imm) &&
         Imm != UINT64_C(0xffffffff);
}], TrailingZeros>;

//===----------------------------------------------------------------------===//
// Instruction Formats
//===----------------------------------------------------------------------===//

include "CapstoneInstrFormats.td"
include "CapstoneInstrFormatsC.td"
include "CapstoneInstrFormatsV.td"

//===----------------------------------------------------------------------===//
// Instruction Class Templates
//===----------------------------------------------------------------------===//

class BranchCC_rri<bits<3> funct3, string opcodestr>
    : RVInstB<funct3, OPC_BRANCH, (outs),
              (ins GPR:$rs1, GPR:$rs2, bare_simm13_lsb0:$imm12),
              opcodestr, "$rs1, $rs2, $imm12">,
      Sched<[WriteJmp, ReadJmp, ReadJmp]> {
  let isBranch = 1;
  let isTerminator = 1;
  let hasSideEffects = 0;
  let mayLoad = 0;
  let mayStore = 0;
}

let hasSideEffects = 0, mayLoad = 1, mayStore = 0 in {
// The base is a CAPABILITY. Every memory access on this target goes through one
// -- there is no integer addressing mode -- and typing it GPR made the register
// allocator copy the pointer into an integer register first. NEITHER instruction
// available for that copy is correct: `addi` drops the tag, and `movc` and
// `cincoffsetimm` both CONSUME a linear source. A linear capability cannot be
// copied, by design, so the allocator must never be asked to; the base stays in
// its class instead.
class Load_ri<bits<3> funct3, string opcodestr, DAGOperand rty = GPR>
    : RVInstI<funct3, OPC_LOAD, (outs rty:$rd), (ins GPCRMem:$rs1, simm12:$imm12),
              opcodestr, "$rd, ${imm12}(${rs1})">;

class HLoad_r<bits<7> funct7, bits<5> funct5, string opcodestr>
    : RVInstR<funct7, 0b100, OPC_SYSTEM, (outs GPR:$rd),
              (ins GPRMemZeroOffset:$rs1), opcodestr, "$rd, $rs1"> {
  let rs2 = funct5;
}
}

// Operands for stores are in the order srcreg, base, offset rather than
// reflecting the order these fields are specified in the instruction
// encoding.
let hasSideEffects = 0, mayLoad = 0, mayStore = 1 in {
class Store_rri<bits<3> funct3, string opcodestr, DAGOperand rty = GPR>
    : RVInstS<funct3, OPC_STORE, (outs),
              (ins rty:$rs2, GPCRMem:$rs1, simm12:$imm12),
              opcodestr, "$rs2, ${imm12}(${rs1})">;

class HStore_rr<bits<7> funct7, string opcodestr>
    : RVInstR<funct7, 0b100, OPC_SYSTEM, (outs),
              (ins GPR:$rs2, GPRMemZeroOffset:$rs1),
               opcodestr, "$rs2, $rs1"> {
  let rd = 0;
}
}

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class ALU_ri<bits<3> funct3, string opcodestr>
    : RVInstI<funct3, OPC_OP_IMM, (outs GPR:$rd), (ins GPR:$rs1, simm12:$imm12),
              opcodestr, "$rd, $rs1, $imm12">,
      Sched<[WriteIALU, ReadIALU]>;

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class Shift_ri<bits<5> imm11_7, bits<3> funct3, string opcodestr>
    : RVInstIShift<imm11_7, funct3, OPC_OP_IMM, (outs GPR:$rd),
                   (ins GPR:$rs1, uimmlog2xlen:$shamt), opcodestr,
                   "$rd, $rs1, $shamt">;

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class ALU_rr<bits<7> funct7, bits<3> funct3, string opcodestr,
             bit Commutable = 0>
    : RVInstR<funct7, funct3, OPC_OP, (outs GPR:$rd), (ins GPR:$rs1, GPR:$rs2),
              opcodestr, "$rd, $rs1, $rs2"> {
  let isCommutable = Commutable;
}

let hasNoSchedulingInfo = 1,
    hasSideEffects = 1, mayLoad = 0, mayStore = 0 in
class CSR_ir<bits<3> funct3, string opcodestr>
    : RVInstI<funct3, OPC_SYSTEM, (outs GPR:$rd), (ins csr_sysreg:$imm12, GPR:$rs1),
              opcodestr, "$rd, $imm12, $rs1">, Sched<[WriteCSR, ReadCSR]>;

let hasNoSchedulingInfo = 1,
    hasSideEffects = 1, mayLoad = 0, mayStore = 0 in
class CSR_ii<bits<3> funct3, string opcodestr>
    : RVInstI<funct3, OPC_SYSTEM, (outs GPR:$rd),
              (ins csr_sysreg:$imm12, uimm5:$rs1),
              opcodestr, "$rd, $imm12, $rs1">, Sched<[WriteCSR]>;

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class ShiftW_ri<bits<7> imm11_5, bits<3> funct3, string opcodestr>
    : RVInstIShiftW<imm11_5, funct3, OPC_OP_IMM_32, (outs GPR:$rd),
                    (ins GPR:$rs1, uimm5:$shamt), opcodestr,
                    "$rd, $rs1, $shamt">;

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class ALUW_rr<bits<7> funct7, bits<3> funct3, string opcodestr,
              bit Commutable = 0>
    : RVInstR<funct7, funct3, OPC_OP_32, (outs GPR:$rd),
              (ins GPR:$rs1, GPR:$rs2), opcodestr, "$rd, $rs1, $rs2"> {
  let isCommutable = Commutable;
}

let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in
class Priv<string opcodestr, bits<7> funct7>
    : RVInstR<funct7, 0b000, OPC_SYSTEM, (outs), (ins), opcodestr, "">;

let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in
class Priv_rr<string opcodestr, bits<7> funct7>
    : RVInstR<funct7, 0b000, OPC_SYSTEM, (outs), (ins GPR:$rs1, GPR:$rs2),
              opcodestr, "$rs1, $rs2"> {
  let rd = 0;
}

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class Unary_r<bits<12> imm12, bits<3> funct3, string opcodestr>
    : RVInstIUnary<imm12, funct3, OPC_OP_IMM, (outs GPR:$rd), (ins GPR:$rs1),
                   opcodestr, "$rd, $rs1">;

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
class UnaryW_r<bits<12> imm12, bits<3> funct3, string opcodestr>
    : RVInstIUnary<imm12, funct3, OPC_OP_IMM_32, (outs GPR:$rd), (ins GPR:$rs1),
                   opcodestr, "$rd, $rs1">;

//===----------------------------------------------------------------------===//
// Instructions
//===----------------------------------------------------------------------===//

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in {
let isReMaterializable = 1, isAsCheapAsAMove = 1,
    IsSignExtendingOpW = 1 in
def LUI : RVInstU<OPC_LUI, (outs GPR:$rd), (ins uimm20_lui:$imm20),
                  "lui", "$rd, $imm20">, Sched<[WriteIALU]>;

def AUIPC : RVInstU<OPC_AUIPC, (outs GPR:$rd), (ins uimm20_auipc:$imm20),
                    "auipc", "$rd, $imm20">, Sched<[WriteIALU]>;

def JAL : RVInstJ<OPC_JAL, (outs GPR:$rd), (ins simm21_lsb0_jal:$imm20),
                  "jal", "$rd, $imm20">, Sched<[WriteJal]>;

def JALR : RVInstI<0b000, OPC_JALR, (outs GPR:$rd),
                   (ins GPR:$rs1, simm12:$imm12),
                   "jalr", "$rd, ${imm12}(${rs1})">,
           Sched<[WriteJalr, ReadJalr]>;

// CJALR: Capability Jump and Link Register
// 1. Save PC+4 to rd (creating a return capability).
// 2. Jump to target in rs1 (checking tag/perms).
def CJALR : RVInstI<0b101, OPC_CAP_OP, (outs GPCR:$rd),
                    (ins GPCR:$rs1, simm12_i64_op:$imm12),
                    "cjalr", "$rd, ${imm12}(${rs1})">;
} // hasSideEffects = 0, mayLoad = 0, mayStore = 0

def BEQ  : BranchCC_rri<0b000, "beq">;
def BNE  : BranchCC_rri<0b001, "bne">;
def BLT  : BranchCC_rri<0b100, "blt">;
def BGE  : BranchCC_rri<0b101, "bge">;
def BLTU : BranchCC_rri<0b110, "bltu">;
def BGEU : BranchCC_rri<0b111, "bgeu">;

let IsSignExtendingOpW = 1 in {
def LB  : Load_ri<0b000, "lb">, Sched<[WriteLDB, ReadMemBase]>;
def LH  : Load_ri<0b001, "lh">, Sched<[WriteLDH, ReadMemBase]>;
def LW  : Load_ri<0b010, "lw">, Sched<[WriteLDW, ReadMemBase]>;
def LBU : Load_ri<0b100, "lbu">, Sched<[WriteLDB, ReadMemBase]>;
def LHU : Load_ri<0b101, "lhu">, Sched<[WriteLDH, ReadMemBase]>;
}

def SB : Store_rri<0b000, "sb">, Sched<[WriteSTB, ReadStoreData, ReadMemBase]>;
def SH : Store_rri<0b001, "sh">, Sched<[WriteSTH, ReadStoreData, ReadMemBase]>;
def SW : Store_rri<0b010, "sw">, Sched<[WriteSTW, ReadStoreData, ReadMemBase]>;

// ADDI isn't always rematerializable, but isReMaterializable will be used as
// a hint which is verified in isReallyTriviallyReMaterializable.
let isReMaterializable = 1, isAsCheapAsAMove = 1 in
def ADDI  : ALU_ri<0b000, "addi">;

let IsSignExtendingOpW = 1 in {
def SLTI  : ALU_ri<0b010, "slti">;
def SLTIU : ALU_ri<0b011, "sltiu">;
}

let isReMaterializable = 1, isAsCheapAsAMove = 1 in {
def XORI  : ALU_ri<0b100, "xori">;
def ORI   : ALU_ri<0b110, "ori">;
}

def ANDI  : ALU_ri<0b111, "andi">;

def SLLI : Shift_ri<0b00000, 0b001, "slli">,
           Sched<[WriteShiftImm, ReadShiftImm]>;
def SRLI : Shift_ri<0b00000, 0b101, "srli">,
           Sched<[WriteShiftImm, ReadShiftImm]>;
def SRAI : Shift_ri<0b01000, 0b101, "srai">,
           Sched<[WriteShiftImm, ReadShiftImm]>;

def ADD  : ALU_rr<0b0000000, 0b000, "add", Commutable=1>,
           Sched<[WriteIALU, ReadIALU, ReadIALU]>;
def SUB  : ALU_rr<0b0100000, 0b000, "sub">,
           Sched<[WriteIALU, ReadIALU, ReadIALU]>;
def SLL  : ALU_rr<0b0000000, 0b001, "sll">,
           Sched<[WriteShiftReg, ReadShiftReg, ReadShiftReg]>;
let IsSignExtendingOpW = 1 in {
def SLT  : ALU_rr<0b0000000, 0b010, "slt">,
           Sched<[WriteIALU, ReadIALU, ReadIALU]>;
def SLTU : ALU_rr<0b0000000, 0b011, "sltu">,
           Sched<[WriteIALU, ReadIALU, ReadIALU]>;
}
def XOR  : ALU_rr<0b0000000, 0b100, "xor", Commutable=1>,
           Sched<[WriteIALU, ReadIALU, ReadIALU]>;
def SRL  : ALU_rr<0b0000000, 0b101, "srl">,
           Sched<[WriteShiftReg, ReadShiftReg, ReadShiftReg]>;
def SRA  : ALU_rr<0b0100000, 0b101, "sra">,
           Sched<[WriteShiftReg, ReadShiftReg, ReadShiftReg]>;
def OR   : ALU_rr<0b0000000, 0b110, "or", Commutable=1>,
           Sched<[WriteIALU, ReadIALU, ReadIALU]>;
def AND  : ALU_rr<0b0000000, 0b111, "and", Commutable=1>,
           Sched<[WriteIALU, ReadIALU, ReadIALU]>;

let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in {
def FENCE : RVInstI<0b000, OPC_MISC_MEM, (outs),
                    (ins fencearg:$pred, fencearg:$succ),
                    "fence", "$pred, $succ">, Sched<[]> {
  bits<4> pred;
  bits<4> succ;

  let rs1 = 0;
  let rd = 0;
  let imm12 = {0b0000,pred,succ};
}

def FENCE_TSO : RVInstI<0b000, OPC_MISC_MEM, (outs), (ins), "fence.tso", "">, Sched<[]> {
  let rs1 = 0;
  let rd = 0;
  let imm12 = {0b1000,0b0011,0b0011};
}

def FENCE_I : RVInstI<0b001, OPC_MISC_MEM, (outs), (ins), "fence.i", "">, Sched<[]> {
  let rs1 = 0;
  let rd = 0;
  let imm12 = 0;
}

def ECALL : RVInstI<0b000, OPC_SYSTEM, (outs), (ins), "ecall", "">, Sched<[WriteJmp]> {
  let rs1 = 0;
  let rd = 0;
  let imm12 = 0;
}

let isTrap = 1 in
def EBREAK : RVInstI<0b000, OPC_SYSTEM, (outs), (ins), "ebreak", "">,
             Sched<[]> {
  let rs1 = 0;
  let rd = 0;
  let imm12 = 1;
}

// This is a de facto standard (as set by GNU binutils) 32-bit unimplemented
// instruction (i.e., it should always trap, if your implementation has invalid
// instruction traps).
let isTrap = 1 in
def UNIMP : RVInstI<0b001, OPC_SYSTEM, (outs), (ins), "unimp", "">,
            Sched<[]> {
  let rs1 = 0;
  let rd = 0;
  let imm12 = 0b110000000000;
}

} // hasSideEffects = 1, mayLoad = 0, mayStore = 0

def CSRRW : CSR_ir<0b001, "csrrw">;
def CSRRS : CSR_ir<0b010, "csrrs">;
def CSRRC : CSR_ir<0b011, "csrrc">;

def CSRRWI : CSR_ii<0b101, "csrrwi">;
def CSRRSI : CSR_ii<0b110, "csrrsi">;
def CSRRCI : CSR_ii<0b111, "csrrci">;

/// RV64I instructions

let Predicates = [IsRV64] in {
def LWU   : Load_ri<0b110, "lwu">, Sched<[WriteLDW, ReadMemBase]>;
def LD    : Load_ri<0b011, "ld">, Sched<[WriteLDD, ReadMemBase]>;
def SD    : Store_rri<0b011, "sd">, Sched<[WriteSTD, ReadStoreData, ReadMemBase]>;

let IsSignExtendingOpW = 1 in {
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def ADDIW : RVInstI<0b000, OPC_OP_IMM_32, (outs GPR:$rd),
                    (ins GPR:$rs1, simm12:$imm12),
                    "addiw", "$rd, $rs1, $imm12">,
            Sched<[WriteIALU32, ReadIALU32]>;

def SLLIW : ShiftW_ri<0b0000000, 0b001, "slliw">,
            Sched<[WriteShiftImm32, ReadShiftImm32]>;
def SRLIW : ShiftW_ri<0b0000000, 0b101, "srliw">,
            Sched<[WriteShiftImm32, ReadShiftImm32]>;
def SRAIW : ShiftW_ri<0b0100000, 0b101, "sraiw">,
            Sched<[WriteShiftImm32, ReadShiftImm32]>;

def ADDW  : ALUW_rr<0b0000000, 0b000, "addw", Commutable=1>,
            Sched<[WriteIALU32, ReadIALU32, ReadIALU32]>;
def SUBW  : ALUW_rr<0b0100000, 0b000, "subw">,
            Sched<[WriteIALU32, ReadIALU32, ReadIALU32]>;
def SLLW  : ALUW_rr<0b0000000, 0b001, "sllw">,
            Sched<[WriteShiftReg32, ReadShiftReg32, ReadShiftReg32]>;
def SRLW  : ALUW_rr<0b0000000, 0b101, "srlw">,
            Sched<[WriteShiftReg32, ReadShiftReg32, ReadShiftReg32]>;
def SRAW  : ALUW_rr<0b0100000, 0b101, "sraw">,
            Sched<[WriteShiftReg32, ReadShiftReg32, ReadShiftReg32]>;
} // IsSignExtendingOpW = 1
} // Predicates = [IsRV64]

//===----------------------------------------------------------------------===//
// Privileged instructions
//===----------------------------------------------------------------------===//

let isBarrier = 1, isReturn = 1, isTerminator = 1 in {
def SRET : Priv<"sret", 0b0001000>, Sched<[]> {
  let rd = 0;
  let rs1 = 0;
  let rs2 = 0b00010;
}

def MRET : Priv<"mret", 0b0011000>, Sched<[]> {
  let rd = 0;
  let rs1 = 0;
  let rs2 = 0b00010;
}

let Predicates = [HasStdExtSmrnmi] in {
def MNRET : Priv<"mnret", 0b0111000>, Sched<[]> {
  let rd = 0;
  let rs1 = 0;
  let rs2 = 0b00010;
}
}// Predicates = [HasStdExtSmrnmi]
} // isBarrier = 1, isReturn = 1, isTerminator = 1


def WFI : Priv<"wfi", 0b0001000>, Sched<[]> {
  let rd = 0;
  let rs1 = 0;
  let rs2 = 0b00101;
}

let Predicates = [HasStdExtSvinval] in {
def SFENCE_W_INVAL : Priv<"sfence.w.inval", 0b0001100>, Sched<[]> {
  let rd = 0;
  let rs1 = 0;
  let rs2 = 0;
}

def SFENCE_INVAL_IR : Priv<"sfence.inval.ir", 0b0001100>, Sched<[]> {
  let rd = 0;
  let rs1 = 0;
  let rs2 = 0b00001;
}
def SINVAL_VMA  : Priv_rr<"sinval.vma", 0b0001011>, Sched<[]>;
def HINVAL_VVMA : Priv_rr<"hinval.vvma", 0b0010011>, Sched<[]>;
def HINVAL_GVMA : Priv_rr<"hinval.gvma", 0b0110011>, Sched<[]>;
} // Predicates = [HasStdExtSvinval]

def SFENCE_VMA  : Priv_rr<"sfence.vma", 0b0001001>, Sched<[]>;

let Predicates = [HasStdExtH] in {
def HFENCE_VVMA : Priv_rr<"hfence.vvma", 0b0010001>, Sched<[]>;
def HFENCE_GVMA : Priv_rr<"hfence.gvma", 0b0110001>, Sched<[]>;

def HLV_B   : HLoad_r<0b0110000, 0b00000, "hlv.b">, Sched<[]>;
def HLV_BU  : HLoad_r<0b0110000, 0b00001, "hlv.bu">, Sched<[]>;
def HLV_H   : HLoad_r<0b0110010, 0b00000, "hlv.h">, Sched<[]>;
def HLV_HU  : HLoad_r<0b0110010, 0b00001, "hlv.hu">, Sched<[]>;
def HLVX_HU : HLoad_r<0b0110010, 0b00011, "hlvx.hu">, Sched<[]>;
def HLV_W   : HLoad_r<0b0110100, 0b00000, "hlv.w">, Sched<[]>;
def HLVX_WU : HLoad_r<0b0110100, 0b00011, "hlvx.wu">, Sched<[]>;
def HSV_B   : HStore_rr<0b0110001, "hsv.b">, Sched<[]>;
def HSV_H   : HStore_rr<0b0110011, "hsv.h">, Sched<[]>;
def HSV_W   : HStore_rr<0b0110101, "hsv.w">, Sched<[]>;
}
let Predicates = [IsRV64, HasStdExtH] in {
def HLV_WU  : HLoad_r<0b0110100, 0b00001, "hlv.wu">, Sched<[]>;
def HLV_D   : HLoad_r<0b0110110, 0b00000, "hlv.d">, Sched<[]>;
def HSV_D   : HStore_rr<0b0110111, "hsv.d">, Sched<[]>;
}

let Predicates = [HasStdExtSmctrOrSsctr] in {
def SCTRCLR : Priv<"sctrclr", 0b0001000>, Sched<[]> {
  let rd = 0;
  let rs1 = 0;
  let rs2 = 0b00100;
}
}

//===----------------------------------------------------------------------===//
// Debug instructions
//===----------------------------------------------------------------------===//

let isBarrier = 1, isReturn = 1, isTerminator = 1 in {
def DRET : Priv<"dret", 0b0111101>, Sched<[]> {
  let rd = 0;
  let rs1 = 0;
  let rs2 = 0b10010;
}
} // isBarrier = 1, isReturn = 1, isTerminator = 1

//===----------------------------------------------------------------------===//
// Assembler Pseudo Instructions (User-Level ISA, Version 2.2, Chapter 20)
//===----------------------------------------------------------------------===//

// Note that the size is 32 because up to 8 32-bit instructions are needed to
// generate an arbitrary 64-bit immediate. However, the size does not really
// matter since PseudoLI is currently only used in the AsmParser where it gets
// expanded to real instructions immediately.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 32,
    isCodeGenOnly = 0, isAsmParserOnly = 1 in
def PseudoLI : Pseudo<(outs GPR:$rd), (ins ixlenimm_li:$imm), [],
                      "li", "$rd, $imm">;

def PseudoLB  : PseudoLoad<"lb">;
def PseudoLBU : PseudoLoad<"lbu">;
def PseudoLH  : PseudoLoad<"lh">;
def PseudoLHU : PseudoLoad<"lhu">;
def PseudoLW  : PseudoLoad<"lw">;

def PseudoSB  : PseudoStore<"sb">;
def PseudoSH  : PseudoStore<"sh">;
def PseudoSW  : PseudoStore<"sw">;

let Predicates = [IsRV64] in {
def PseudoLWU : PseudoLoad<"lwu">;
def PseudoLD  : PseudoLoad<"ld">;
def PseudoSD  : PseudoStore<"sd">;
} // Predicates = [IsRV64]

def : InstAlias<"nop",           (ADDI      X0,      X0,           0), 3>;
def : InstAlias<"li $rd, $imm",  (ADDI GPR:$rd,      X0, simm12:$imm), 2>;
def : InstAlias<"mv $rd, $rs",   (ADDI GPR:$rd, GPR:$rs,           0)>;

def : InstAlias<"not $rd, $rs",  (XORI GPR:$rd, GPR:$rs,      -1)>;
def : InstAlias<"neg $rd, $rs",  (SUB  GPR:$rd,      X0, GPR:$rs)>;

let Predicates = [IsRV64] in {
def : InstAlias<"negw $rd, $rs",   (SUBW  GPR:$rd,      X0, GPR:$rs)>;
def : InstAlias<"sext.w $rd, $rs", (ADDIW GPR:$rd, GPR:$rs,       0)>;
} // Predicates = [IsRV64]

def : InstAlias<"seqz $rd, $rs", (SLTIU GPR:$rd, GPR:$rs,       1)>;
def : InstAlias<"snez $rd, $rs", (SLTU  GPR:$rd,      X0, GPR:$rs)>;
def : InstAlias<"sltz $rd, $rs", (SLT   GPR:$rd, GPR:$rs,      X0)>;
def : InstAlias<"sgtz $rd, $rs", (SLT   GPR:$rd,      X0, GPR:$rs)>;

// sgt/sgtu are recognised by the GNU assembler but the canonical slt/sltu
// form will always be printed. Therefore, set a zero weight.
def : InstAlias<"sgt $rd, $rs, $rt", (SLT GPR:$rd, GPR:$rt, GPR:$rs), 0>;
def : InstAlias<"sgtu $rd, $rs, $rt", (SLTU GPR:$rd, GPR:$rt, GPR:$rs), 0>;

def : InstAlias<"beqz $rs, $offset",
                (BEQ GPR:$rs,      X0, bare_simm13_lsb0:$offset)>;
def : InstAlias<"bnez $rs, $offset",
                (BNE GPR:$rs,      X0, bare_simm13_lsb0:$offset)>;
def : InstAlias<"blez $rs, $offset",
                (BGE      X0, GPR:$rs, bare_simm13_lsb0:$offset)>;
def : InstAlias<"bgez $rs, $offset",
                (BGE GPR:$rs,      X0, bare_simm13_lsb0:$offset)>;
def : InstAlias<"bltz $rs, $offset",
                (BLT GPR:$rs,      X0, bare_simm13_lsb0:$offset)>;
def : InstAlias<"bgtz $rs, $offset",
                (BLT      X0, GPR:$rs, bare_simm13_lsb0:$offset)>;

// Always output the canonical mnemonic for the pseudo branch instructions.
// The GNU tools emit the canonical mnemonic for the branch pseudo instructions
// as well (e.g. "bgt" will be recognised by the assembler but never printed by
// objdump). Match this behaviour by setting a zero weight.
def : InstAlias<"bgt $rs, $rt, $offset",
                (BLT  GPR:$rt, GPR:$rs, bare_simm13_lsb0:$offset), 0>;
def : InstAlias<"ble $rs, $rt, $offset",
                (BGE  GPR:$rt, GPR:$rs, bare_simm13_lsb0:$offset), 0>;
def : InstAlias<"bgtu $rs, $rt, $offset",
                (BLTU GPR:$rt, GPR:$rs, bare_simm13_lsb0:$offset), 0>;
def : InstAlias<"bleu $rs, $rt, $offset",
                (BGEU GPR:$rt, GPR:$rs, bare_simm13_lsb0:$offset), 0>;

def : InstAlias<"j $offset",   (JAL X0, simm21_lsb0_jal:$offset)>;
def : InstAlias<"jal $offset", (JAL X1, simm21_lsb0_jal:$offset)>;

// Non-zero offset aliases of "jalr" are the lowest weight, followed by the
// two-register form, then the one-register forms and finally "ret".
def : InstAlias<"jr $rs",                (JALR      X0, GPR:$rs, 0), 3>;
def : InstAlias<"jr ${offset}(${rs})",   (JALR      X0, GPR:$rs, simm12:$offset)>;
def : InstAlias<"jalr $rs",              (JALR      X1, GPR:$rs, 0), 3>;
def : InstAlias<"jalr ${offset}(${rs})", (JALR      X1, GPR:$rs, simm12:$offset)>;
def : InstAlias<"jalr $rd, $rs",         (JALR GPR:$rd, GPR:$rs, 0), 2>;
def : InstAlias<"ret",                   (JALR      X0,      X1, 0), 4>;

// Non-canonical forms for jump targets also accepted by the assembler.
def : InstAlias<"jr $rs, $offset",        (JALR      X0, GPR:$rs, simm12:$offset), 0>;
def : InstAlias<"jalr $rs, $offset",      (JALR      X1, GPR:$rs, simm12:$offset), 0>;
def : InstAlias<"jalr $rd, $rs, $offset", (JALR GPR:$rd, GPR:$rs, simm12:$offset), 0>;
def : InstAlias<"jr (${rs})",             (JALR      X0, GPR:$rs, 0), 0>;
def : InstAlias<"jalr (${rs})",           (JALR      X1, GPR:$rs, 0), 0>;
def : InstAlias<"jalr $rd, (${rs})",      (JALR GPR:$rd, GPR:$rs, 0), 0>;

def : InstAlias<"fence", (FENCE 0xF, 0xF)>; // 0xF == iorw

let Predicates = [HasStdExtZihintpause] in
def : InstAlias<"pause", (FENCE 0x1, 0x0)>; // 0x1 == w

def : InstAlias<"rdinstret $rd", (CSRRS GPR:$rd, INSTRET.Encoding, X0), 2>;
def : InstAlias<"rdcycle $rd",   (CSRRS GPR:$rd, CYCLE.Encoding, X0), 2>;
def : InstAlias<"rdtime $rd",    (CSRRS GPR:$rd, TIME.Encoding, X0), 2>;

let Predicates = [IsRV32] in {
def : InstAlias<"rdinstreth $rd", (CSRRS GPR:$rd, INSTRETH.Encoding, X0), 2>;
def : InstAlias<"rdcycleh $rd",   (CSRRS GPR:$rd, CYCLEH.Encoding, X0), 2>;
def : InstAlias<"rdtimeh $rd",    (CSRRS GPR:$rd, TIMEH.Encoding, X0), 2>;
} // Predicates = [IsRV32]

def : InstAlias<"csrr $rd, $csr", (CSRRS GPR:$rd, csr_sysreg:$csr,      X0)>;
def : InstAlias<"csrw $csr, $rs", (CSRRW      X0, csr_sysreg:$csr, GPR:$rs)>;
def : InstAlias<"csrs $csr, $rs", (CSRRS      X0, csr_sysreg:$csr, GPR:$rs)>;
def : InstAlias<"csrc $csr, $rs", (CSRRC      X0, csr_sysreg:$csr, GPR:$rs)>;

def : InstAlias<"csrwi $csr, $imm", (CSRRWI X0, csr_sysreg:$csr, uimm5:$imm)>;
def : InstAlias<"csrsi $csr, $imm", (CSRRSI X0, csr_sysreg:$csr, uimm5:$imm)>;
def : InstAlias<"csrci $csr, $imm", (CSRRCI X0, csr_sysreg:$csr, uimm5:$imm)>;

let EmitPriority = 0 in {
def : InstAlias<"csrw $csr, $imm", (CSRRWI X0, csr_sysreg:$csr, uimm5:$imm)>;
def : InstAlias<"csrs $csr, $imm", (CSRRSI X0, csr_sysreg:$csr, uimm5:$imm)>;
def : InstAlias<"csrc $csr, $imm", (CSRRCI X0, csr_sysreg:$csr, uimm5:$imm)>;

def : InstAlias<"csrrw $rd, $csr, $imm", (CSRRWI GPR:$rd, csr_sysreg:$csr, uimm5:$imm)>;
def : InstAlias<"csrrs $rd, $csr, $imm", (CSRRSI GPR:$rd, csr_sysreg:$csr, uimm5:$imm)>;
def : InstAlias<"csrrc $rd, $csr, $imm", (CSRRCI GPR:$rd, csr_sysreg:$csr, uimm5:$imm)>;
}

def : InstAlias<"sfence.vma",     (SFENCE_VMA      X0, X0), 2>;
def : InstAlias<"sfence.vma $rs", (SFENCE_VMA GPR:$rs, X0)>;

def : InstAlias<"hfence.gvma",     (HFENCE_GVMA      X0, X0), 2>;
def : InstAlias<"hfence.gvma $rs", (HFENCE_GVMA GPR:$rs, X0)>;

def : InstAlias<"hfence.vvma",     (HFENCE_VVMA      X0, X0), 2>;
def : InstAlias<"hfence.vvma $rs", (HFENCE_VVMA GPR:$rs, X0)>;

let Predicates = [HasStdExtZihintntl] in {
  def : InstAlias<"ntl.p1",     (ADD   X0, X0, X2)>;
  def : InstAlias<"ntl.pall",   (ADD   X0, X0, X3)>;
  def : InstAlias<"ntl.s1",     (ADD   X0, X0, X4)>;
  def : InstAlias<"ntl.all",    (ADD   X0, X0, X5)>;
} // Predicates = [HasStdExtZihintntl]

let EmitPriority = 0 in {
def : InstAlias<"lb $rd, (${rs1})",
                (LB  GPR:$rd, GPCR:$rs1, 0)>;
def : InstAlias<"lh $rd, (${rs1})",
                (LH  GPR:$rd, GPCR:$rs1, 0)>;
def : InstAlias<"lw $rd, (${rs1})",
                (LW  GPR:$rd, GPCR:$rs1, 0)>;
def : InstAlias<"lbu $rd, (${rs1})",
                (LBU  GPR:$rd, GPCR:$rs1, 0)>;
def : InstAlias<"lhu $rd, (${rs1})",
                (LHU  GPR:$rd, GPCR:$rs1, 0)>;

def : InstAlias<"sb $rs2, (${rs1})",
                (SB  GPR:$rs2, GPCR:$rs1, 0)>;
def : InstAlias<"sh $rs2, (${rs1})",
                (SH  GPR:$rs2, GPCR:$rs1, 0)>;
def : InstAlias<"sw $rs2, (${rs1})",
                (SW  GPR:$rs2, GPCR:$rs1, 0)>;

def : InstAlias<"add $rd, $rs1, $imm12",
                (ADDI  GPR:$rd, GPR:$rs1, simm12:$imm12)>;
def : InstAlias<"and $rd, $rs1, $imm12",
                (ANDI  GPR:$rd, GPR:$rs1, simm12:$imm12)>;
def : InstAlias<"xor $rd, $rs1, $imm12",
                (XORI  GPR:$rd, GPR:$rs1, simm12:$imm12)>;
def : InstAlias<"or $rd, $rs1, $imm12",
                (ORI  GPR:$rd, GPR:$rs1, simm12:$imm12)>;
def : InstAlias<"sll $rd, $rs1, $shamt",
                (SLLI  GPR:$rd, GPR:$rs1, uimmlog2xlen:$shamt)>;
def : InstAlias<"srl $rd, $rs1, $shamt",
                (SRLI  GPR:$rd, GPR:$rs1, uimmlog2xlen:$shamt)>;
def : InstAlias<"sra $rd, $rs1, $shamt",
                (SRAI  GPR:$rd, GPR:$rs1, uimmlog2xlen:$shamt)>;
let Predicates = [IsRV64] in {
def : InstAlias<"lwu $rd, (${rs1})",
                (LWU  GPR:$rd, GPCR:$rs1, 0)>;
def : InstAlias<"ld $rd, (${rs1})",
                (LD  GPR:$rd, GPCR:$rs1, 0)>;
def : InstAlias<"sd $rs2, (${rs1})",
                (SD  GPR:$rs2, GPCR:$rs1, 0)>;

def : InstAlias<"addw $rd, $rs1, $imm12",
                (ADDIW  GPR:$rd, GPR:$rs1, simm12:$imm12)>;
def : InstAlias<"sllw $rd, $rs1, $shamt",
                (SLLIW  GPR:$rd, GPR:$rs1, uimm5:$shamt)>;
def : InstAlias<"srlw $rd, $rs1, $shamt",
                (SRLIW  GPR:$rd, GPR:$rs1, uimm5:$shamt)>;
def : InstAlias<"sraw $rd, $rs1, $shamt",
                (SRAIW  GPR:$rd, GPR:$rs1, uimm5:$shamt)>;
} // Predicates = [IsRV64]
def : InstAlias<"slt $rd, $rs1, $imm12",
                (SLTI  GPR:$rd, GPR:$rs1, simm12:$imm12)>;
def : InstAlias<"sltu $rd, $rs1, $imm12",
                (SLTIU  GPR:$rd, GPR:$rs1, simm12:$imm12)>;
}

def : MnemonicAlias<"move", "mv">;

// The SCALL and SBREAK instructions were renamed to ECALL and EBREAK in
// version 2.1 of the user-level ISA. Like the GNU toolchain, we still accept
// the old name for backwards compatibility.
def : MnemonicAlias<"scall", "ecall">;
def : MnemonicAlias<"sbreak", "ebreak">;

def : InstAlias<"zext.b $rd, $rs", (ANDI GPR:$rd, GPR:$rs, 0xFF)>;

let Predicates = [HasStdExtZicfilp] in {
def : InstAlias<"lpad $imm20", (AUIPC X0, uimm20:$imm20)>;
}

//===----------------------------------------------------------------------===//
// .insn directive instructions
//===----------------------------------------------------------------------===//

def AnyRegOperand : AsmOperandClass {
  let Name = "AnyRegOperand";
  let RenderMethod = "addRegOperands";
  let PredicateMethod = "isAnyReg";
}

def AnyReg : Operand<XLenVT> {
  let OperandType = "OPERAND_REGISTER";
  let ParserMatchClass = AnyRegOperand;
}

// isCodeGenOnly = 1 to hide them from the tablegened assembly parser.
let isCodeGenOnly = 1, hasSideEffects = 1, mayLoad = 1, mayStore = 1,
    hasNoSchedulingInfo = 1 in {
def Insn16 : RVInst16<(outs), (ins uimm16:$value), "", "", [], InstFormatOther> {
  bits<16> value;

  let Inst{15-0} = value;
  let AsmString = ".insn 0x2, $value";
}
def Insn32 : RVInst<(outs), (ins uimm32:$value), "", "", [], InstFormatOther> {
  bits<32> value;

  let Inst{31-0} = value;
  let AsmString = ".insn 0x4, $value";
}
def Insn48 : RVInst48<(outs), (ins uimm48:$value), "", "", [], InstFormatOther> {
  bits<48> value;
  let Inst{47-0} = value;
  let AsmString = ".insn 0x6, $value";
}
def Insn64 : RVInst64<(outs), (ins uimm64:$value), "", "", [], InstFormatOther> {
  bits<64> value;
  let Inst{63-0} = value;
  let AsmString = ".insn 0x8, $value";
}
} // isCodeGenOnly, hasSideEffects, mayLoad, mayStore, hasNoSchedulingInfo

// isCodeGenOnly = 1 to hide them from the tablegened assembly parser.
let isCodeGenOnly = 1, hasSideEffects = 1, mayLoad = 1, mayStore = 1,
    hasNoSchedulingInfo = 1 in {
def InsnR : DirectiveInsnR<(outs AnyReg:$rd), (ins uimm7_opcode:$opcode, uimm3:$funct3,
                                                   uimm7:$funct7, AnyReg:$rs1,
                                                   AnyReg:$rs2),
                           "$opcode, $funct3, $funct7, $rd, $rs1, $rs2">;
def InsnR4 : DirectiveInsnR4<(outs AnyReg:$rd), (ins uimm7_opcode:$opcode,
                                                     uimm3:$funct3,
                                                     uimm2:$funct2,
                                                     AnyReg:$rs1, AnyReg:$rs2,
                                                     AnyReg:$rs3),
                            "$opcode, $funct3, $funct2, $rd, $rs1, $rs2, $rs3">;
def InsnI : DirectiveInsnI<(outs AnyReg:$rd), (ins uimm7_opcode:$opcode, uimm3:$funct3,
                                                   AnyReg:$rs1, simm12:$imm12),
                           "$opcode, $funct3, $rd, $rs1, $imm12">;
def InsnI_Mem : DirectiveInsnI<(outs AnyReg:$rd), (ins uimm7_opcode:$opcode,
                                                       uimm3:$funct3,
                                                       AnyReg:$rs1,
                                                       simm12:$imm12),
                               "$opcode, $funct3, $rd, ${imm12}(${rs1})">;
def InsnB : DirectiveInsnB<(outs), (ins uimm7_opcode:$opcode, uimm3:$funct3,
                                        AnyReg:$rs1, AnyReg:$rs2,
                                        bare_simm13_lsb0:$imm12),
                           "$opcode, $funct3, $rs1, $rs2, $imm12">;
def InsnU : DirectiveInsnU<(outs AnyReg:$rd), (ins uimm7_opcode:$opcode,
                                                   uimm20_lui:$imm20),
                           "$opcode, $rd, $imm20">;
def InsnJ : DirectiveInsnJ<(outs AnyReg:$rd), (ins uimm7_opcode:$opcode,
                                                   simm21_lsb0_jal:$imm20),
                           "$opcode, $rd, $imm20">;
def InsnS : DirectiveInsnS<(outs), (ins uimm7_opcode:$opcode, uimm3:$funct3,
                                        AnyReg:$rs2, AnyReg:$rs1,
                                        simm12:$imm12),
                           "$opcode, $funct3, $rs2, ${imm12}(${rs1})">;
} // isCodeGenOnly, hasSideEffects, mayLoad, mayStore, hasNoSchedulingInfo

// Use InstAliases to match these so that we can combine the insn and format
// into a mnemonic to use as the key for the tablegened asm matcher table. The
// parser will take care of creating these fake mnemonics and will only do it
// for known formats.
let EmitPriority = 0 in {
def : InstAlias<".insn_r $opcode, $funct3, $funct7, $rd, $rs1, $rs2",
                (InsnR AnyReg:$rd, uimm7_opcode:$opcode, uimm3:$funct3, uimm7:$funct7,
                       AnyReg:$rs1, AnyReg:$rs2)>;
// Accept 4 register form of ".insn r" as alias for ".insn r4".
def : InstAlias<".insn_r $opcode, $funct3, $funct2, $rd, $rs1, $rs2, $rs3",
                (InsnR4 AnyReg:$rd, uimm7_opcode:$opcode, uimm3:$funct3, uimm2:$funct2,
                        AnyReg:$rs1, AnyReg:$rs2, AnyReg:$rs3)>;
def : InstAlias<".insn_r4 $opcode, $funct3, $funct2, $rd, $rs1, $rs2, $rs3",
                (InsnR4 AnyReg:$rd, uimm7_opcode:$opcode, uimm3:$funct3, uimm2:$funct2,
                        AnyReg:$rs1, AnyReg:$rs2, AnyReg:$rs3)>;
def : InstAlias<".insn_i $opcode, $funct3, $rd, $rs1, $imm12",
                (InsnI AnyReg:$rd, uimm7_opcode:$opcode, uimm3:$funct3, AnyReg:$rs1,
                       simm12:$imm12)>;
def : InstAlias<".insn_i $opcode, $funct3, $rd, ${imm12}(${rs1})",
                (InsnI_Mem AnyReg:$rd, uimm7_opcode:$opcode, uimm3:$funct3,
                           AnyReg:$rs1, simm12:$imm12)>;
def : InstAlias<".insn_i $opcode, $funct3, $rd, (${rs1})",
                (InsnI_Mem AnyReg:$rd, uimm7_opcode:$opcode, uimm3:$funct3,
                           AnyReg:$rs1, 0)>;
def : InstAlias<".insn_b $opcode, $funct3, $rs1, $rs2, $imm12",
                (InsnB uimm7_opcode:$opcode, uimm3:$funct3, AnyReg:$rs1,
                       AnyReg:$rs2, bare_simm13_lsb0:$imm12)>;
// Accept sb as an alias for b.
def : InstAlias<".insn_sb $opcode, $funct3, $rs1, $rs2, $imm12",
                (InsnB uimm7_opcode:$opcode, uimm3:$funct3, AnyReg:$rs1,
                       AnyReg:$rs2, bare_simm13_lsb0:$imm12)>;
def : InstAlias<".insn_u $opcode, $rd, $imm20",
                (InsnU AnyReg:$rd, uimm7_opcode:$opcode, uimm20_lui:$imm20)>;
def : InstAlias<".insn_j $opcode, $rd, $imm20",
                (InsnJ AnyReg:$rd, uimm7_opcode:$opcode, simm21_lsb0_jal:$imm20)>;
// Accept uj as an alias for j.
def : InstAlias<".insn_uj $opcode, $rd, $imm20",
                (InsnJ AnyReg:$rd, uimm7_opcode:$opcode, simm21_lsb0_jal:$imm20)>;
def : InstAlias<".insn_s $opcode, $funct3, $rs2, ${imm12}(${rs1})",
                (InsnS uimm7_opcode:$opcode, uimm3:$funct3, AnyReg:$rs2,
                       AnyReg:$rs1, simm12:$imm12)>;
def : InstAlias<".insn_s $opcode, $funct3, $rs2, (${rs1})",
                (InsnS uimm7_opcode:$opcode, uimm3:$funct3, AnyReg:$rs2,
                       AnyReg:$rs1, 0)>;
}

//===----------------------------------------------------------------------===//
// Pseudo-instructions and codegen patterns
//
// Naming convention: For 'generic' pattern classes, we use the naming
// convention PatTy1Ty2. For pattern classes which offer a more complex
// expansion, prefix the class name, e.g. BccPat.
//===----------------------------------------------------------------------===//

/// Generic pattern classes

class PatGpr<SDPatternOperator OpNode, RVInst Inst, ValueType vt = XLenVT>
    : Pat<(vt (OpNode (vt GPR:$rs1))), (Inst GPR:$rs1)>;
class PatGprGpr<SDPatternOperator OpNode, RVInst Inst, ValueType vt1 = XLenVT,
                ValueType vt2 = XLenVT>
    : Pat<(vt1 (OpNode (vt1 GPR:$rs1), (vt2 GPR:$rs2))), (Inst GPR:$rs1, GPR:$rs2)>;

class PatGprImm<SDPatternOperator OpNode, RVInst Inst, ImmLeaf ImmType,
                ValueType vt = XLenVT>
    : Pat<(vt (OpNode (vt GPR:$rs1), ImmType:$imm)),
          (Inst GPR:$rs1, ImmType:$imm)>;
class PatGprSimm12<SDPatternOperator OpNode, RVInstI Inst>
    : PatGprImm<OpNode, Inst, simm12>;
class PatGprUimmLog2XLen<SDPatternOperator OpNode, RVInstIShift Inst>
    : PatGprImm<OpNode, Inst, uimmlog2xlen>;

/// Predicates

def assertsexti32 : PatFrag<(ops node:$src), (assertsext node:$src), [{
  return cast<VTSDNode>(N->getOperand(1))->getVT().bitsLE(MVT::i32);
}]>;
def sexti16 : ComplexPattern<XLenVT, 1, "selectSExtBits<16>">;

def sexti32 : ComplexPattern<i64, 1, "selectSExtBits<32>">;
def gi_sexti32 : GIComplexOperandMatcher<s64, "selectSExtBits<32>">,
                 GIComplexPatternEquiv<sexti32>;

def assertzexti32 : PatFrag<(ops node:$src), (assertzext node:$src), [{
  return cast<VTSDNode>(N->getOperand(1))->getVT().bitsLE(MVT::i32);
}]>;

def zexti32 : ComplexPattern<i64, 1, "selectZExtBits<32>">;
def gi_zexti32 : GIComplexOperandMatcher<s64, "selectZExtBits<32>">,
                 GIComplexPatternEquiv<zexti32>;

def zexti16 : ComplexPattern<XLenVT, 1, "selectZExtBits<16>">;
def gi_zexti16 : GIComplexOperandMatcher<s32, "selectZExtBits<16>">,
                 GIComplexPatternEquiv<zexti16>;

def zexti8 : ComplexPattern<XLenVT, 1, "selectZExtBits<8>">;
def gi_zexti8  : GIComplexOperandMatcher<s32, "selectZExtBits<8>">,
                 GIComplexPatternEquiv<zexti8>;

def ext : PatFrags<(ops node:$A), [(sext node:$A), (zext node:$A)]>;

class binop_oneuse<SDPatternOperator operator>
    : PatFrag<(ops node:$A, node:$B),
              (operator node:$A, node:$B)> {
  let HasOneUse = 1;
}

def and_oneuse : binop_oneuse<and>;
def mul_oneuse : binop_oneuse<mul>;

def mul_const_oneuse : PatFrag<(ops node:$A, node:$B),
                               (mul node:$A, node:$B), [{
  if (auto *N1C = dyn_cast<ConstantSDNode>(N->getOperand(1)))
    return N1C->hasOneUse();
  return false;
}]>;

class unop_oneuse<SDPatternOperator operator>
    : PatFrag<(ops node:$A),
              (operator node:$A)> {
  let HasOneUse = 1;
}

def sext_oneuse   : unop_oneuse<sext>;
def zext_oneuse   : unop_oneuse<zext>;
def anyext_oneuse : unop_oneuse<anyext>;
def ext_oneuse    : unop_oneuse<ext>;
def fpext_oneuse  : unop_oneuse<any_fpextend>;

def 33signbits_node : PatLeaf<(i64 GPR:$src), [{
  return CurDAG->ComputeNumSignBits(Op) > 32;
}]>;

class immop_oneuse<ImmLeaf leaf> : PatLeaf<(leaf), [{
  return N->hasOneUse();
}]> {
  let GISelPredicateCode = [{
    return MRI.hasOneNonDBGUse(MI.getOperand(0).getReg());
  }];
}

/// Simple arithmetic operations

def : PatGprGpr<add, ADD>;
def : PatGprSimm12<add, ADDI>;
def : PatGprGpr<sub, SUB>;
def : PatGprGpr<or, OR>;
def : PatGprSimm12<or, ORI>;
def : PatGprGpr<and, AND>;
def : PatGprSimm12<and, ANDI>;
def : PatGprGpr<xor, XOR>;
def : PatGprSimm12<xor, XORI>;
def : PatGprUimmLog2XLen<shl, SLLI>;
def : PatGprUimmLog2XLen<srl, SRLI>;
def : PatGprUimmLog2XLen<sra, SRAI>;

// Select 'or' as ADDI if the immediate bits are known to be 0 in $rs1. This
// can improve compressibility.
def capstone_or_disjoint : PatFrag<(ops node:$lhs, node:$rhs), (or node:$lhs, node:$rhs),[{
  return orDisjoint(N);
}]>;
def : PatGprSimm12<capstone_or_disjoint, ADDI>;

def add_like : PatFrags<(ops node:$lhs, node:$rhs),
                        [(capstone_or_disjoint node:$lhs, node:$rhs),
                         (add  node:$lhs, node:$rhs)]>;

def capstone_xor_like : PatFrags<(ops node:$lhs, node:$rhs),
                              [(capstone_or_disjoint node:$lhs, node:$rhs),
                               (xor  node:$lhs, node:$rhs)]>;

// negate of low bit can be done via two (compressible) shifts.  The negate
// is never compressible since rs1 and rd can't be the same register.
def : Pat<(i32 (sub 0, (and_oneuse GPR:$rs, 1))),
          (SRAI (i32 (SLLI $rs, 31)), 31)>, Requires<[IsRV32]>;
def : Pat<(i64 (sub 0, (and_oneuse GPR:$rs, 1))),
          (SRAI (i64 (SLLI $rs, 63)), 63)>, Requires<[IsRV64]>;

// AND with leading/trailing ones mask exceeding simm32/simm12.
def : Pat<(i64 (and GPR:$rs, immop_oneuse<LeadingOnesMask>:$mask)),
          (SLLI (i64 (SRLI $rs, (TrailingZeros imm:$mask))),
                (TrailingZeros imm:$mask))>;
def : Pat<(XLenVT (and GPR:$rs, immop_oneuse<TrailingOnesMask>:$mask)),
          (SRLI (XLenVT (SLLI $rs, (XLenSubTrailingOnes imm:$mask))),
                (XLenSubTrailingOnes imm:$mask))>;

// Match both a plain shift and one where the shift amount is masked (this is
// typically introduced when the legalizer promotes the shift amount and
// zero-extends it). For Capstone, the mask is unnecessary as shifts in the base
// ISA only read the least significant 5 bits (RV32I) or 6 bits (RV64I).
def shiftMaskXLen : ComplexPattern<XLenVT, 1, "selectShiftMaskXLen", [], [], 0>;
def shiftMask32   : ComplexPattern<i64, 1, "selectShiftMask32", [], [], 0>;
// FIXME: This is labelled as handling 's32', however the ComplexPattern it
// refers to handles both i32 and i64 based on the HwMode. Currently this LLT
// parameter appears to be ignored so this pattern works for both, however we
// should add a LowLevelTypeByHwMode, and use that to define our XLenLLT instead
// here.
def GIShiftMaskXLen :
    GIComplexOperandMatcher<s32, "selectShiftMaskXLen">,
    GIComplexPatternEquiv<shiftMaskXLen>;
def GIShiftMask32 :
    GIComplexOperandMatcher<s64, "selectShiftMask32">,
    GIComplexPatternEquiv<shiftMask32>;

class shiftop<SDPatternOperator operator>
    : PatFrag<(ops node:$val, node:$count),
              (operator node:$val, (XLenVT (shiftMaskXLen node:$count)))>;
class shiftopw<SDPatternOperator operator>
    : PatFrag<(ops node:$val, node:$count),
              (operator node:$val, (i64 (shiftMask32 node:$count)))>;

def : PatGprGpr<shiftop<shl>, SLL>;
def : PatGprGpr<shiftop<srl>, SRL>;
def : PatGprGpr<shiftop<sra>, SRA>;

// This is a special case of the ADD instruction used to facilitate the use of a
// fourth operand to emit a relocation on a symbol relating to this instruction.
// The relocation does not affect any bits of the instruction itself but is used
// as a hint to the linker.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, isCodeGenOnly = 0 in
def PseudoAddTPRel : Pseudo<(outs GPR:$rd),
                            (ins GPR:$rs1, GPR:$rs2, tprel_add_symbol:$src), [],
                            "add", "$rd, $rs1, $rs2, $src">;

/// FrameIndex calculations

// Transforms frameindex -> tframeindex.
def to_tframeindex : SDNodeXForm<frameindex, [{
  return CurDAG->getTargetFrameIndex(N->getIndex(), N->getValueType(0));
}]>;

def : GICustomOperandRenderer<"renderFrameIndex">,
      GISDNodeXFormEquiv<to_tframeindex>;

def : Pat<(frameindex:$fi), (ADDI (iPTR (to_tframeindex $fi)), 0)>;

def : Pat<(add_like frameindex:$fi, simm12:$offset),
          (ADDI (iPTR (to_tframeindex $fi)), simm12:$offset)>;

def GIAddrRegImm :
  GIComplexOperandMatcher<s32, "selectAddrRegImm">,
  GIComplexPatternEquiv<AddrRegImm>;

/// Stack probing

let hasSideEffects = 1, mayLoad = 1, mayStore = 1, isCodeGenOnly = 1,
    Defs = [X2], Uses = [X2] in {
// Probed stack allocation of a constant size, used in function prologues when
// stack-clash protection is enabled.
def PROBED_STACKALLOC : Pseudo<(outs),
                               (ins GPR:$target),
                               []>,
                               Sched<[]>;
def PROBED_STACKALLOC_RVV : Pseudo<(outs),
                                   (ins GPR:$target),
                                   []>,
                                   Sched<[]>;
let usesCustomInserter = 1 in
def PROBED_STACKALLOC_DYN : Pseudo<(outs),
                               (ins GPR:$target),
                               [(capstone_probed_alloca GPR:$target)]>,
                               Sched<[]>;
}

/// HI and ADD_LO address nodes.

// Pseudo for a rematerializable LUI+ADDI sequence for loading an address.
// It will be expanded after register allocation.
// FIXME: The scheduling information does not reflect the multiple instructions.
let Size = 8, isReMaterializable = 1 in
def PseudoMovAddr : Pseudo<(outs GPR:$dst), (ins uimm20_lui:$hi, simm12:$lo), []>,
                    Sched<[WriteIALU]>;

def capstone_hi_oneuse : unop_oneuse<capstone_hi>;
def addr_hi_lo : PatFrag<(ops node:$hi, node:$lo),
                         (capstone_add_lo (capstone_hi_oneuse node:$hi), node:$lo)>;

def : Pat<(addr_hi_lo tglobaladdr:$hi, tglobaladdr:$lo),
          (PseudoMovAddr tglobaladdr:$hi, tglobaladdr:$lo)>;
def : Pat<(addr_hi_lo tblockaddress:$hi, tblockaddress:$lo),
          (PseudoMovAddr tblockaddress:$hi, tblockaddress:$lo)>;
def : Pat<(addr_hi_lo tjumptable:$hi, tjumptable:$lo),
          (PseudoMovAddr tjumptable:$hi, tjumptable:$lo)>;
def : Pat<(addr_hi_lo tconstpool:$hi, tconstpool:$lo),
          (PseudoMovAddr tconstpool:$hi, tconstpool:$lo)>;

def : Pat<(capstone_hi tglobaladdr:$in), (LUI tglobaladdr:$in)>;
def : Pat<(capstone_hi tblockaddress:$in), (LUI tblockaddress:$in)>;
def : Pat<(capstone_hi tjumptable:$in), (LUI tjumptable:$in)>;
def : Pat<(capstone_hi tconstpool:$in), (LUI tconstpool:$in)>;

def : Pat<(capstone_add_lo GPR:$hi, tglobaladdr:$lo),
          (ADDI GPR:$hi, tglobaladdr:$lo)>;
def : Pat<(capstone_add_lo GPR:$hi, tblockaddress:$lo),
          (ADDI GPR:$hi, tblockaddress:$lo)>;
def : Pat<(capstone_add_lo GPR:$hi, tjumptable:$lo),
          (ADDI GPR:$hi, tjumptable:$lo)>;
def : Pat<(capstone_add_lo GPR:$hi, tconstpool:$lo),
          (ADDI GPR:$hi, tconstpool:$lo)>;

/// TLS address nodes.

def : Pat<(capstone_hi tglobaltlsaddr:$in), (LUI tglobaltlsaddr:$in)>;
def : Pat<(capstone_add_tprel GPR:$rs1, GPR:$rs2, tglobaltlsaddr:$src),
          (PseudoAddTPRel GPR:$rs1, GPR:$rs2, tglobaltlsaddr:$src)>;
def : Pat<(capstone_add_lo GPR:$src, tglobaltlsaddr:$lo),
          (ADDI GPR:$src, tglobaltlsaddr:$lo)>;

/// Setcc

def : PatGprGpr<setlt, SLT>;
def : PatGprSimm12<setlt, SLTI>;
def : PatGprGpr<setult, SLTU>;
def : PatGprSimm12<setult, SLTIU>;

// Capstone doesn't have general instructions for integer setne/seteq, but we can
// check for equality with 0. These ComplexPatterns rewrite the setne/seteq into
// something that can be compared with 0.
// These ComplexPatterns must be used in pairs.
def capstone_setne : ComplexPattern<XLenVT, 1, "selectSETNE", [setcc]>;
def capstone_seteq : ComplexPattern<XLenVT, 1, "selectSETEQ", [setcc]>;

// Define pattern expansions for setcc operations that aren't directly
// handled by a Capstone instruction.
def : Pat<(capstone_seteq (XLenVT GPR:$rs1)), (SLTIU GPR:$rs1, 1)>;
def : Pat<(capstone_setne (XLenVT GPR:$rs1)), (SLTU (XLenVT X0), GPR:$rs1)>;
def : Pat<(XLenVT (setne (XLenVT GPR:$rs1), -1)), (SLTIU GPR:$rs1, -1)>;
def : Pat<(XLenVT (seteq (XLenVT (and GPR:$rs, immop_oneuse<TrailingOnesMask>:$mask)), 0)),
          (SLTIU (XLenVT (SLLI GPR:$rs, (XLenSubTrailingOnes imm:$mask))), 1)>;
def : Pat<(XLenVT (setne (XLenVT (and GPR:$rs, immop_oneuse<TrailingOnesMask>:$mask)), 0)),
          (SLTU (XLenVT X0), (XLenVT (SLLI GPR:$rs, (XLenSubTrailingOnes imm:$mask))))>;

def IntCCtoCapstoneCC : SDNodeXForm<capstone_selectcc, [{
  ISD::CondCode CC = cast<CondCodeSDNode>(N->getOperand(2))->get();
  CapstoneCC::CondCode BrCC = getCapstoneCCForIntCC(CC);
  return CurDAG->getTargetConstant(BrCC, SDLoc(N), Subtarget->getXLenVT());
}]>;

def capstone_selectcc_frag : PatFrag<(ops node:$lhs, node:$rhs, node:$cc,
                                       node:$truev, node:$falsev),
                                  (capstone_selectcc node:$lhs, node:$rhs,
                                                  node:$cc, node:$truev,
                                                  node:$falsev), [{}],
                                  IntCCtoCapstoneCC>;

multiclass SelectCC_GPR_rrirr<DAGOperand valty, ValueType vt> {
  let usesCustomInserter = 1 in
  def _Using_CC_GPR : Pseudo<(outs valty:$dst),
                             (ins GPR:$lhs, GPR:$rhs, cond_code:$cc,
                              valty:$truev, valty:$falsev),
                             [(set valty:$dst,
                               (capstone_selectcc_frag:$cc (XLenVT GPR:$lhs), GPR:$rhs, cond,
                                                        (vt valty:$truev), valty:$falsev))]>;
  // Explicitly select 0 in the condition to X0. The register coalescer doesn't
  // always do it.
  def : Pat<(capstone_selectcc_frag:$cc (XLenVT GPR:$lhs), 0, cond, (vt valty:$truev),
                                     valty:$falsev),
            (!cast<Instruction>(NAME#"_Using_CC_GPR") GPR:$lhs, (XLenVT X0),
             (IntCCtoCapstoneCC $cc), valty:$truev, valty:$falsev)>;
}

let Predicates = [NoConditionalMoveFusion] in
defm Select_GPR : SelectCC_GPR_rrirr<GPR, XLenVT>;

// Both types are now HwMode types (CLenVT and XLenVT), so the pseudo expands
// consistently in each mode. It used to mix a HwMode type with a fixed c128,
// which silently produced only the RV32 half. lowerSELECT still expands a
// capability select to a branch, so this is the pseudo that path emits.
defm Select_GPRCAP : SelectCC_GPR_rrirr<GPCR, CLenVT>;

class SelectCompressOpt<CondCode Cond>
    : Pat<(capstone_selectcc_frag:$select (XLenVT GPR:$lhs), simm12_no6:$Constant, Cond,
                                       (XLenVT GPR:$truev), GPR:$falsev),
    (Select_GPR_Using_CC_GPR (XLenVT (ADDI GPR:$lhs, (NegImm simm12:$Constant))), (XLenVT X0),
                          (IntCCtoCapstoneCC $select), GPR:$truev, GPR:$falsev)>;

def OptForMinSize : Predicate<"MF ? MF->getFunction().hasMinSize() : false">;

let Predicates = [HasStdExtC, OptForMinSize] in {
  def : SelectCompressOpt<SETEQ>;
  def : SelectCompressOpt<SETNE>;
}

multiclass SelectCC_GPR_riirr<DAGOperand valty, DAGOperand imm> {
  let usesCustomInserter = 1 in
  def Select_# valty #_Using_ # NAME
      : Pseudo<(outs valty:$dst),
               (ins valty:$lhs, imm:$imm, cond_code:$cc,
                valty:$truev, valty:$falsev), []>;
}

let Predicates = [IsRV32] in {
def : Pat<(i32 (setlt (i32 GPR:$rs1), 0)), (SRLI GPR:$rs1, 31)>; // compressible
}
let Predicates = [IsRV64] in {
def : Pat<(i64 (setlt (i64 GPR:$rs1), 0)), (SRLI GPR:$rs1, 63)>; // compressible
def : Pat<(i64 (setlt (sext_inreg GPR:$rs1, i32), 0)), (SRLIW GPR:$rs1, 31)>;
}

/// Branches and jumps

// Match `capstone_brcc` and lower to the appropriate Capstone branch instruction.
multiclass BccPat<CondCode Cond, RVInstB Inst> {
  def : Pat<(capstone_brcc (XLenVT GPR:$rs1), GPR:$rs2, Cond, bb:$imm12),
            (Inst GPR:$rs1, GPR:$rs2, bare_simm13_lsb0_bb:$imm12)>;
  // Explicitly select 0 to X0. The register coalescer doesn't always do it.
  def : Pat<(capstone_brcc (XLenVT GPR:$rs1), 0, Cond, bb:$imm12),
            (Inst GPR:$rs1, (XLenVT X0), bare_simm13_lsb0_bb:$imm12)>;
}

class BrccCompressOpt<CondCode Cond, RVInstB Inst>
    : Pat<(capstone_brcc GPR:$lhs, simm12_no6:$Constant, Cond, bb:$place),
          (Inst (XLenVT (ADDI GPR:$lhs, (NegImm simm12:$Constant))),
                (XLenVT X0), bb:$place)>;

defm : BccPat<SETEQ, BEQ>;
defm : BccPat<SETNE, BNE>;
defm : BccPat<SETLT, BLT>;
defm : BccPat<SETGE, BGE>;
defm : BccPat<SETULT, BLTU>;
defm : BccPat<SETUGE, BGEU>;

let Predicates = [HasStdExtZca, OptForMinSize] in {
  def : BrccCompressOpt<SETEQ, BEQ>;
  def : BrccCompressOpt<SETNE, BNE>;
}

class LongBccPseudo : Pseudo<(outs),
                             (ins GPR:$rs1, GPR:$rs2, simm21_lsb0_jal:$imm20),
                             []> {
  let Size = 8;
  let isBarrier = 1;
  let isBranch = 1;
  let hasSideEffects = 0;
  let mayStore = 0;
  let mayLoad = 0;
  let isAsmParserOnly = 1;
  let hasNoSchedulingInfo = 1;
}

def PseudoLongBEQ : LongBccPseudo;
def PseudoLongBNE : LongBccPseudo;
def PseudoLongBLT : LongBccPseudo;
def PseudoLongBGE : LongBccPseudo;
def PseudoLongBLTU : LongBccPseudo;
def PseudoLongBGEU : LongBccPseudo;

let isBarrier = 1, isBranch = 1, isTerminator = 1 in
def PseudoBR : Pseudo<(outs), (ins simm21_lsb0_jal:$imm20), [(br bb:$imm20)]>,
               PseudoInstExpansion<(JAL X0, simm21_lsb0_jal:$imm20)>;

let Predicates = [NoStdExtZicfilp],
    isBarrier = 1, isBranch = 1, isIndirectBranch = 1, isTerminator = 1 in
def PseudoBRIND : Pseudo<(outs), (ins GPRJALR:$rs1, simm12:$imm12), []>,
                  PseudoInstExpansion<(JALR X0, GPR:$rs1, simm12:$imm12)>;

let Predicates = [HasStdExtZicfilp],
    isBarrier = 1, isBranch = 1, isIndirectBranch = 1, isTerminator = 1 in {
def PseudoBRINDNonX7 : Pseudo<(outs), (ins GPRJALRNonX7:$rs1, simm12:$imm12), []>,
                       PseudoInstExpansion<(JALR X0, GPR:$rs1, simm12:$imm12)>;
def PseudoBRINDX7 : Pseudo<(outs), (ins GPRX7:$rs1, simm12:$imm12), []>,
                    PseudoInstExpansion<(JALR X0, GPR:$rs1, simm12:$imm12)>;
}

// For Zicfilp, need to avoid using X7/T2 for indirect branches which need
// landing pad.
let Predicates = [HasStdExtZicfilp] in {
def : Pat<(brind GPRJALRNonX7:$rs1), (PseudoBRINDNonX7 GPRJALRNonX7:$rs1, 0)>;
def : Pat<(brind (add GPRJALRNonX7:$rs1, simm12:$imm12)),
          (PseudoBRINDNonX7 GPRJALRNonX7:$rs1, simm12:$imm12)>;

def : Pat<(capstone_sw_guarded_brind GPRX7:$rs1), (PseudoBRINDX7 GPRX7:$rs1, 0)>;
def : Pat<(capstone_sw_guarded_brind (add GPRX7:$rs1, simm12:$imm12)),
          (PseudoBRINDX7 GPRX7:$rs1, simm12:$imm12)>;
}

let Predicates = [NoStdExtZicfilp] in {
def : Pat<(brind GPRJALR:$rs1), (PseudoBRIND GPRJALR:$rs1, 0)>;
def : Pat<(brind (add GPRJALR:$rs1, simm12:$imm12)),
          (PseudoBRIND GPRJALR:$rs1, simm12:$imm12)>;
}

// PseudoCALLReg is a generic pseudo instruction for calls which will eventually
// expand to auipc and jalr while encoding, with any given register used as the
// destination.
// Define AsmString to print "call" when compile with -S flag.
// Define isCodeGenOnly = 0 to support parsing assembly "call" instruction.
let isCall = 1, isBarrier = 1, isCodeGenOnly = 0, Size = 8, hasSideEffects = 0,
    mayStore = 0, mayLoad = 0 in
def PseudoCALLReg : Pseudo<(outs GPR:$rd), (ins call_symbol:$func), [],
                           "call", "$rd, $func">,
                    Sched<[WriteIALU, WriteJalr, ReadJalr]>;

// PseudoCALL is a pseudo instruction which will eventually expand to auipc
// and jalr while encoding. This is desirable, as an auipc+jalr pair with
// R_Capstone_CALL and R_Capstone_RELAX relocations can be be relaxed by the linker
// if the offset fits in a signed 21-bit immediate.
// Define AsmString to print "call" when compile with -S flag.
// Define isCodeGenOnly = 0 to support parsing assembly "call" instruction.
let isCall = 1, Defs = [X1], isCodeGenOnly = 0, Size = 8, hasSideEffects = 0,
    mayLoad = 0, mayStore = 0 in
def PseudoCALL : Pseudo<(outs), (ins call_symbol:$func), [],
                        "call", "$func">,
                 Sched<[WriteIALU, WriteJalr, ReadJalr]>;

// No direct-call patterns. LowerCall forces every global call indirect through
// LGA on this target (a code capability has to be derived, not named), so these
// never matched; with the call target typed as a capability they cannot.


def : Pat<(capstone_sret_glue), (SRET)>;
def : Pat<(capstone_mret_glue), (MRET)>;
let Predicates = [HasStdExtSmrnmi] in
def : Pat<(capstone_mnret_glue), (MNRET)>;

let isCall = 1, Defs = [X1] in {
let Predicates = [NoStdExtZicfilp] in
// No pattern: CapstoneISD::CALL/TAIL are selected in
// CapstoneDAGToDAGISel::selectCall. What matters here is the operand CLASS --
// a call target is a capability, and routing it through GPR made the register
// allocator copy it into an integer register, which is an `addi` and therefore
// an UNTAGGED target for cjalr.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def PseudoCALLIndirect : Pseudo<(outs), (ins GPCRJALR:$rs1),
                                [(capstone_call GPCRJALR:$rs1)]>,
                         // Use CJALR
                         PseudoInstExpansion<(CJALR C1, GPCR:$rs1, 0)>;
let Predicates = [HasStdExtZicfilp] in {
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def PseudoCALLIndirectNonX7 : Pseudo<(outs), (ins GPCRJALRNonC7:$rs1),
                                     [(capstone_call GPCRJALRNonC7:$rs1)]>,
                              PseudoInstExpansion<(CJALR C1, GPCR:$rs1, 0)>;
// For large code model, non-indirect calls could be software-guarded
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def PseudoCALLIndirectX7 : Pseudo<(outs), (ins GPCRC7:$rs1),
                                  [(capstone_sw_guarded_call GPCRC7:$rs1)]>,
                           PseudoInstExpansion<(CJALR C1, GPCR:$rs1, 0)>;
}
}

let isBarrier = 1, isReturn = 1, isTerminator = 1 in
def PseudoRET : Pseudo<(outs), (ins), [(capstone_ret_glue)]>,
                PseudoInstExpansion<(CJALR C0, C1, 0)>; // Use CJALR

// PseudoTAIL is a pseudo instruction similar to PseudoCALL and will eventually
// expand to auipc and jalr while encoding.
// Define AsmString to print "tail" when compile with -S flag.
let isCall = 1, isTerminator = 1, isReturn = 1, isBarrier = 1, Uses = [X2],
    Size = 8, isCodeGenOnly = 0, hasSideEffects = 0, mayLoad = 0,
    mayStore = 0 in
def PseudoTAIL : Pseudo<(outs), (ins call_symbol:$dst), [],
                        "tail", "$dst">,
                 Sched<[WriteIALU, WriteJalr, ReadJalr]>;

let isCall = 1, isTerminator = 1, isReturn = 1, isBarrier = 1, Uses = [X2] in {
let Predicates = [NoStdExtZicfilp] in
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def PseudoTAILIndirect : Pseudo<(outs), (ins GPCRTC:$rs1),
                                [(capstone_tail GPCRTC:$rs1)]>,
                                // Use CJALR
                         PseudoInstExpansion<(CJALR C0, GPCR:$rs1, 0)>;
let Predicates = [HasStdExtZicfilp] in {
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def PseudoTAILIndirectNonX7 : Pseudo<(outs), (ins GPCRTCNonC7:$rs1),
                                     [(capstone_tail GPCRTCNonC7:$rs1)]>,
                              PseudoInstExpansion<(CJALR C0, GPCR:$rs1, 0)>;
// For large code model, non-indirect calls could be software-guarded
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def PseudoTAILIndirectX7 : Pseudo<(outs), (ins GPCRC7:$rs1),
                                  [(capstone_sw_guarded_tail GPCRC7:$rs1)]>,
                           PseudoInstExpansion<(CJALR C0, GPCR:$rs1, 0)>;
}
}

// As for the direct call above: a tail call to a symbol goes through LGA too.

let isCall = 0, isBarrier = 1, isBranch = 1, isTerminator = 1, Size = 8,
    isCodeGenOnly = 0, hasSideEffects = 0, mayStore = 0, mayLoad = 0 in
def PseudoJump : Pseudo<(outs GPR:$rd), (ins pseudo_jump_symbol:$target), [],
                        "jump", "$target, $rd">,
                 Sched<[WriteIALU, WriteJalr, ReadJalr]>;

// Pseudo for a rematerializable constant materialization sequence.
// This is an experimental feature enabled by
// -capstone-use-rematerializable-movimm in CapstoneISelDAGToDAG.cpp
// It will be expanded after register allocation.
// FIXME: The scheduling information does not reflect the multiple instructions.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 8,
    isReMaterializable = 1 in
def PseudoMovImm : Pseudo<(outs GPR:$dst), (ins i32imm:$imm), []>,
                   Sched<[WriteIALU]>;

let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 8, isCodeGenOnly = 0,
    isAsmParserOnly = 1 in
def PseudoLLA : Pseudo<(outs GPR:$dst), (ins bare_symbol:$src), [],
                       "lla", "$dst, $src">;

// Refer to comment on PseudoLI for explanation of Size=32
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 8, isCodeGenOnly = 0,
    isAsmParserOnly = 1 in
def PseudoLLAImm : Pseudo<(outs GPR:$dst), (ins ixlenimm_li_restricted:$imm), [],
                          "lla", "$dst, $imm">;
def : Pat<(capstone_lla tglobaladdr:$in), (PseudoLLA tglobaladdr:$in)>;
def : Pat<(capstone_lla tblockaddress:$in), (PseudoLLA tblockaddress:$in)>;
def : Pat<(capstone_lla tjumptable:$in), (PseudoLLA tjumptable:$in)>;
def : Pat<(capstone_lla tconstpool:$in), (PseudoLLA tconstpool:$in)>;

let hasSideEffects = 0, mayLoad = 1, mayStore = 0, Size = 8, isCodeGenOnly = 0,
    isAsmParserOnly = 1 in
def PseudoLGA : Pseudo<(outs GPR:$dst), (ins bare_symbol:$src), [],
                       "lga", "$dst, $src">;

let hasSideEffects = 0, mayLoad = 1, mayStore = 0, Size = 8, isCodeGenOnly = 0,
    isAsmParserOnly = 1 in
def PseudoLA : Pseudo<(outs GPR:$dst), (ins bare_symbol:$src), [],
                      "la", "$dst, $src">;

// Refer to comment on PseudoLI for explanation of Size=32
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 32,
    isCodeGenOnly = 0, isAsmParserOnly = 1 in
def PseudoLAImm : Pseudo<(outs GPR:$rd), (ins ixlenimm_li_restricted:$imm), [],
                         "la", "$rd, $imm">;

let hasSideEffects = 0, mayLoad = 1, mayStore = 0, Size = 8, isCodeGenOnly = 0,
    isAsmParserOnly = 1 in
def PseudoLA_TLS_IE : Pseudo<(outs GPR:$dst), (ins bare_symbol:$src), [],
                             "la.tls.ie", "$dst, $src">;

let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 8, isCodeGenOnly = 0,
    isAsmParserOnly = 1 in
def PseudoLA_TLS_GD : Pseudo<(outs GPR:$dst), (ins bare_symbol:$src), [],
                             "la.tls.gd", "$dst, $src">;

let hasSideEffects = 0, mayLoad = 1, mayStore = 0, Size = 32, isCodeGenOnly = 0 in
def PseudoLA_TLSDESC : Pseudo<(outs GPR:$dst), (ins bare_symbol:$src), [],
                             "la.tlsdesc", "$dst, $src">;

def TLSDESCCallSymbol : AsmOperandClass {
  let Name = "TLSDESCCallSymbol";
  let RenderMethod = "addImmOperands";
  let DiagnosticType = "InvalidTLSDESCCallSymbol";
  let DiagnosticString = "operand must be a symbol with %tlsdesc_call specifier";
  let ParserMethod = "parseOperandWithSpecifier";
}

// A bare symbol with the %tlsdesc_call variant.
def tlsdesc_call_symbol : Operand<XLenVT> {
  let ParserMatchClass = TLSDESCCallSymbol;
}
// This is a special case of the JALR instruction used to facilitate the use of a
// fourth operand to emit a relocation on a symbol relating to this instruction.
// The relocation does not affect any bits of the instruction itself but is used
// as a hint to the linker.
let isCall = 1, isBarrier = 1, isCodeGenOnly = 0, Size = 8, hasSideEffects = 0,
    mayStore = 0, mayLoad = 0 in
def PseudoTLSDESCCall : Pseudo<(outs GPR:$rd),
                         (ins GPR:$rs1, simm12:$imm12, tlsdesc_call_symbol:$src), [],
                         "jalr", "$rd, ${imm12}(${rs1}), $src">,
                         Sched<[WriteJalr, ReadJalr]> {
  let Defs = [X10];
  let Uses = [X10];
}


/// Sign/Zero Extends

// There are single-instruction versions of these in Zbb, so disable these
// Pseudos if that extension is present.
let hasSideEffects = 0, mayLoad = 0,
    mayStore = 0, isCodeGenOnly = 0, isAsmParserOnly = 1 in {
def PseudoSEXT_B : Pseudo<(outs GPR:$rd), (ins GPR:$rs), [], "sext.b", "$rd, $rs">;
def PseudoSEXT_H : Pseudo<(outs GPR:$rd), (ins GPR:$rs), [], "sext.h", "$rd, $rs">;
// rv64's sext.w is defined above, using InstAlias<"sext.w ...
// zext.b is defined above, using InstAlias<"zext.b ...
def PseudoZEXT_H : Pseudo<(outs GPR:$rd), (ins GPR:$rs), [], "zext.h", "$rd, $rs">;
} // hasSideEffects = 0, ...

let Predicates = [IsRV64], hasSideEffects = 0, mayLoad = 0, mayStore = 0,
  isCodeGenOnly = 0, isAsmParserOnly = 1 in {
def PseudoZEXT_W : Pseudo<(outs GPR:$rd), (ins GPR:$rs), [], "zext.w", "$rd, $rs">;
} // Predicates = [IsRV64], ...

/// Loads

class LdPat<PatFrag LoadOp, RVInst Inst, ValueType vt = XLenVT>
    : Pat<(vt (LoadOp (AddrRegImm (CLenVT GPCRMem:$rs1), simm12:$imm12))),
          (Inst GPCRMem:$rs1, simm12:$imm12)>;

def : LdPat<sextloadi8, LB>;
def : LdPat<extloadi8, LBU>; // Prefer unsigned due to no c.lb in Zcb.
def : LdPat<sextloadi16, LH>;
def : LdPat<extloadi16, LH>;
def : LdPat<load, LW, i32>;
def : LdPat<zextloadi8, LBU>;
def : LdPat<zextloadi16, LHU>;

/// Stores

class StPat<PatFrag StoreOp, RVInst Inst, RegisterClass StTy,
            ValueType vt>
    : Pat<(StoreOp (vt StTy:$rs2), (AddrRegImm (CLenVT GPCRMem:$rs1),
                   simm12:$imm12)),
          (Inst StTy:$rs2, GPCRMem:$rs1, simm12:$imm12)>;

def : StPat<truncstorei8, SB, GPR, XLenVT>;
def : StPat<truncstorei16, SH, GPR, XLenVT>;
def : StPat<store, SW, GPR, i32>;

/// Fences

// Refer to Table A.6 in the version 2.3 draft of the Capstone Instruction Set
// Manual: Volume I.

// fence acquire -> fence r, rw
def : Pat<(atomic_fence (XLenVT 4), (timm)), (FENCE 0b10, 0b11)>;
// fence release -> fence rw, w
def : Pat<(atomic_fence (XLenVT 5), (timm)), (FENCE 0b11, 0b1)>;
// fence acq_rel -> fence.tso
def : Pat<(atomic_fence (XLenVT 6), (timm)), (FENCE_TSO)>;
// fence seq_cst -> fence rw, rw
def : Pat<(atomic_fence (XLenVT 7), (timm)), (FENCE 0b11, 0b11)>;

// Lowering for atomic load and store is defined in CapstoneInstrInfoA.td.
// Although these are lowered to fence+load/store instructions defined in the
// base RV32I/RV64I ISA, this lowering is only used when the A extension is
// present. This is necessary as it isn't valid to mix __atomic_* libcalls
// with inline atomic operations for the same object.

/// Access to system registers

// Helpers for defining specific operations. They are defined for each system
// register separately. Side effect is not used because dependencies are
// expressed via use-def properties.

class ReadSysReg<SysReg SR, list<Register> Regs>
  : Pseudo<(outs GPR:$rd), (ins),
           [(set GPR:$rd, (XLenVT (capstone_read_csr (XLenVT SR.Encoding))))]>,
    PseudoInstExpansion<(CSRRS GPR:$rd, SR.Encoding, X0)> {
  let hasSideEffects = 0;
  let Uses = Regs;
}

class WriteSysReg<SysReg SR, list<Register> Regs>
  : Pseudo<(outs), (ins GPR:$val),
           [(capstone_write_csr (XLenVT SR.Encoding), (XLenVT GPR:$val))]>,
    PseudoInstExpansion<(CSRRW X0, SR.Encoding, GPR:$val)> {
  let hasSideEffects = 0;
  let Defs = Regs;
}

class WriteSysRegImm<SysReg SR, list<Register> Regs>
  : Pseudo<(outs), (ins uimm5:$val),
           [(capstone_write_csr (XLenVT SR.Encoding), uimm5:$val)]>,
    PseudoInstExpansion<(CSRRWI X0, SR.Encoding, uimm5:$val)> {
  let hasSideEffects = 0;
  let Defs = Regs;
}

class SwapSysReg<SysReg SR, list<Register> Regs>
  : Pseudo<(outs GPR:$rd), (ins GPR:$val),
           [(set GPR:$rd, (capstone_swap_csr (XLenVT SR.Encoding), (XLenVT GPR:$val)))]>,
    PseudoInstExpansion<(CSRRW GPR:$rd, SR.Encoding, GPR:$val)> {
  let hasSideEffects = 0;
  let Uses = Regs;
  let Defs = Regs;
}

class SwapSysRegImm<SysReg SR, list<Register> Regs>
  : Pseudo<(outs GPR:$rd), (ins uimm5:$val),
           [(set GPR:$rd, (XLenVT (capstone_swap_csr (XLenVT SR.Encoding), uimm5:$val)))]>,
    PseudoInstExpansion<(CSRRWI GPR:$rd, SR.Encoding, uimm5:$val)> {
  let hasSideEffects = 0;
  let Uses = Regs;
  let Defs = Regs;
}

class ClearSysReg<SysReg SR, list<Register> Regs>
  : Pseudo<(outs), (ins GPR:$val),
           [(capstone_clear_csr (XLenVT SR.Encoding), (XLenVT GPR:$val))]>,
    PseudoInstExpansion<(CSRRC X0, SR.Encoding, GPR:$val)> {
  let hasSideEffects = 0;
  let Uses = Regs;
  let Defs = Regs;
}

class ClearSysRegImm<SysReg SR, list<Register> Regs>
  : Pseudo<(outs), (ins uimm5:$val),
           [(capstone_clear_csr (XLenVT SR.Encoding), uimm5:$val)]>,
    PseudoInstExpansion<(CSRRCI X0, SR.Encoding, uimm5:$val)> {
  let hasSideEffects = 0;
  let Uses = Regs;
  let Defs = Regs;
}

class SetSysReg<SysReg SR, list<Register> Regs>
  : Pseudo<(outs), (ins GPR:$val),
           [(capstone_set_csr (XLenVT SR.Encoding), (XLenVT GPR:$val))]>,
    PseudoInstExpansion<(CSRRS X0, SR.Encoding, GPR:$val)> {
  let hasSideEffects = 0;
  let Uses = Regs;
  let Defs = Regs;
}

class SetSysRegImm<SysReg SR, list<Register> Regs>
  : Pseudo<(outs), (ins uimm5:$val),
           [(capstone_set_csr (XLenVT SR.Encoding), uimm5:$val)]>,
    PseudoInstExpansion<(CSRRSI X0, SR.Encoding, uimm5:$val)> {
  let hasSideEffects = 0;
  let Uses = Regs;
  let Defs = Regs;
}

def ReadFRM : ReadSysReg<SysRegFRM, [FRM]>;
let hasPostISelHook = 1 in {
def WriteFRM : WriteSysReg<SysRegFRM, [FRM]>;
def WriteFRMImm : WriteSysRegImm<SysRegFRM, [FRM]>;
def SwapFRMImm : SwapSysRegImm<SysRegFRM, [FRM]>;
}

def WriteVXRMImm : WriteSysRegImm<SysRegVXRM, [VXRM]>;

let hasSideEffects = true in {
def ReadFFLAGS : ReadSysReg<SysRegFFLAGS, [FFLAGS]>;
def WriteFFLAGS : WriteSysReg<SysRegFFLAGS, [FFLAGS]>;
}

let hasPostISelHook = 1 in {
def ReadFCSR : ReadSysReg<SysRegFCSR, [FRM, FFLAGS]>;
def WriteFCSR : WriteSysReg<SysRegFCSR, [FRM, FFLAGS]>;
def WriteFCSRImm : WriteSysRegImm<SysRegFCSR, [FRM, FFLAGS]>;
def ClearFCSR : ClearSysReg<SysRegFCSR, [FRM, FFLAGS]>;
def ClearFCSRImm : ClearSysRegImm<SysRegFCSR, [FRM, FFLAGS]>;
def SetFCSR : SetSysReg<SysRegFCSR, [FRM, FFLAGS]>;
def SetFCSRImm : SetSysRegImm<SysRegFCSR, [FRM, FFLAGS]>;
}

/// Other pseudo-instructions

// Pessimistically assume the stack pointer will be clobbered
let Defs = [X2], Uses = [X2] in {
def ADJCALLSTACKDOWN : Pseudo<(outs), (ins i32imm:$amt1, i32imm:$amt2),
                              [(callseq_start timm:$amt1, timm:$amt2)]>;
def ADJCALLSTACKUP   : Pseudo<(outs), (ins i32imm:$amt1, i32imm:$amt2),
                              [(callseq_end timm:$amt1, timm:$amt2)]>;
} // Defs = [X2], Uses = [X2]

/// RV64 patterns

let Predicates = [IsRV64, NoStdExtZba] in {
def : Pat<(i64 (and GPR:$rs1, 0xffffffff)), (SRLI (i64 (SLLI GPR:$rs1, 32)), 32)>;

// If we're shifting a 32-bit zero extended value left by 0-31 bits, use 2
// shifts instead of 3. This can occur when unsigned is used to index an array.
def : Pat<(i64 (shl (and GPR:$rs1, 0xffffffff), uimm5:$shamt)),
          (SRLI (i64 (SLLI GPR:$rs1, 32)), (ImmSubFrom32 uimm5:$shamt))>;
} // Predicates = [IsRV64, NoStdExtZba]

class binop_allhusers<SDPatternOperator operator>
    : PatFrag<(ops node:$lhs, node:$rhs),
              (XLenVT (operator node:$lhs, node:$rhs)), [{
  return hasAllHUsers(N);
}]> {
  let GISelPredicateCode = [{ return hasAllHUsers(MI); }];
}

// PatFrag to allow ADDW/SUBW/MULW/SLLW to be selected from i64 add/sub/mul/shl
// if only the lower 32 bits of their result is used.
class binop_allwusers<SDPatternOperator operator>
    : PatFrag<(ops node:$lhs, node:$rhs), (i64 (operator node:$lhs, node:$rhs)),
              [{
  return hasAllWUsers(N);
}]> {
  let GISelPredicateCode = [{ return hasAllWUsers(MI); }];
}

def sexti32_allwusers : PatFrag<(ops node:$src),
                                (sext_inreg node:$src, i32), [{
  return hasAllWUsers(N);
}]>;

def ImmSExt32 : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(SignExtend64<32>(N->getSExtValue()),
                                   SDLoc(N), N->getValueType(0));
}]>;
// Look for constants where the upper 32 bits are 0, but sign extending bit 31
// would be an simm12.
def u32simm12 : ImmLeaf<XLenVT, [{
  return isUInt<32>(Imm) && isInt<12>(SignExtend64<32>(Imm));
}], ImmSExt32>;

let Predicates = [IsRV64] in {

def : Pat<(i64 (and GPR:$rs, immop_oneuse<LeadingOnesWMask>:$mask)),
          (SLLI (i64 (SRLIW $rs, (TrailingZeros imm:$mask))),
                (TrailingZeros imm:$mask))>;

/// sext and zext

// Sign extend is not needed if all users are W instructions.
def : Pat<(sexti32_allwusers GPR:$rs1), (XLenVT GPR:$rs1)>;

def : Pat<(sext_inreg GPR:$rs1, i32), (ADDIW GPR:$rs1, 0)>;

/// ALU operations

def : Pat<(i64 (srl (and GPR:$rs1, 0xffffffff), uimm5:$shamt)),
          (SRLIW GPR:$rs1, uimm5:$shamt)>;
def : Pat<(i64 (srl (shl GPR:$rs1, (i64 32)), uimm6gt32:$shamt)),
          (SRLIW GPR:$rs1, (ImmSub32 uimm6gt32:$shamt))>;
def : Pat<(sra (sext_inreg GPR:$rs1, i32), uimm5:$shamt),
          (SRAIW GPR:$rs1, uimm5:$shamt)>;
def : Pat<(i64 (sra (shl GPR:$rs1, (i64 32)), uimm6gt32:$shamt)),
          (SRAIW GPR:$rs1, (ImmSub32 uimm6gt32:$shamt))>;

def : PatGprGpr<shiftopw<capstone_sllw>, SLLW>;
def : PatGprGpr<shiftopw<capstone_srlw>, SRLW>;
def : PatGprGpr<shiftopw<capstone_sraw>, SRAW>;

// Select W instructions if only the lower 32 bits of the result are used.
def : PatGprGpr<binop_allwusers<add>, ADDW>;
def : PatGprSimm12<binop_allwusers<add>, ADDIW>;
def : PatGprImm<binop_allwusers<add>, ADDIW, u32simm12>;
def : PatGprGpr<binop_allwusers<sub>, SUBW>;
def : PatGprImm<binop_allwusers<shl>, SLLIW, uimm5>;

// If this is a shr of a value sign extended from i32, and all the users only
// use the lower 32 bits, we can use an sraiw to remove the sext_inreg. This
// occurs because SimplifyDemandedBits prefers srl over sra.
def : Pat<(binop_allwusers<srl> (sext_inreg GPR:$rs1, i32), uimm5:$shamt),
          (SRAIW GPR:$rs1, uimm5:$shamt)>;

// Use binop_allwusers to recover immediates that may have been broken by
// SimplifyDemandedBits.
def : Pat<(binop_allwusers<and> GPR:$rs1, 0xffffffff),
          (COPY GPR:$rs1)>;
def : PatGprImm<binop_allwusers<and>, ANDI, u32simm12>;
def : PatGprImm<binop_allwusers<or>,  ORI,  u32simm12>;
def : PatGprImm<binop_allwusers<xor>, XORI, u32simm12>;

// Select 'or' as ADDIW if the immediate bits are known to be 0 in $rs1 and
// $rs1 is sign extended. This can improve compressibility. Using ADDIW gives
// more power to CapstoneOptWInstrs.
def : Pat<(capstone_or_disjoint 33signbits_node:$rs1, simm12:$imm),
          (ADDIW $rs1, simm12:$imm)>;

/// Loads

def : LdPat<sextloadi32, LW, i64>;
def : LdPat<extloadi32, LW, i64>;
def : LdPat<zextloadi32, LWU, i64>;
def : LdPat<load, LD, i64>;

/// Stores

def : StPat<truncstorei32, SW, GPR, i64>;
def : StPat<store, SD, GPR, i64>;
} // Predicates = [IsRV64]

// On RV64, we can directly read these 64-bit counter CSRs.
let Predicates = [IsRV64] in {
/// readcyclecounter
def : Pat<(i64 (readcyclecounter)), (CSRRS CYCLE.Encoding, (XLenVT X0))>;
/// readsteadycounter
def : Pat<(i64 (readsteadycounter)), (CSRRS TIME.Encoding, (XLenVT X0))>;
}

// On RV32, ReadCounterWide will be expanded to the suggested loop reading both
// halves of 64-bit counter CSRs.
let Predicates = [IsRV32], usesCustomInserter = 1, hasNoSchedulingInfo = 1 in
def ReadCounterWide : Pseudo<(outs GPR:$lo, GPR:$hi), (ins i32imm:$csr_lo, i32imm:$csr_hi),
                             [(set GPR:$lo, GPR:$hi,
                              (capstone_read_counter_wide csr_sysreg:$csr_lo, csr_sysreg:$csr_hi))],
                             "", "">;

/// traps

// We lower `trap` to `unimp`, as this causes a hard exception on nearly all
// systems.
def : Pat<(trap), (UNIMP)>;

// We lower `debugtrap` to `ebreak`, as this will get the attention of the
// debugger if possible.
def : Pat<(debugtrap), (EBREAK)>;

let Predicates = [IsRV64], Uses = [X5],
    Defs = [X1, X6, X7, X28, X29, X30, X31], Size = 8 in
def HWASAN_CHECK_MEMACCESS_SHORTGRANULES
  : Pseudo<(outs), (ins GPRJALR:$ptr, i32imm:$accessinfo),
           [(int_hwasan_check_memaccess_shortgranules (i64 X5), GPRJALR:$ptr,
                                                      (i32 timm:$accessinfo))]>;

// This gets lowered into a 20-byte instruction sequence (at most)
let hasSideEffects = 0, mayLoad = 1, mayStore = 0,
    Defs = [ X6, X7, X28, X29, X30, X31 ], Size = 20 in {
def KCFI_CHECK
  : Pseudo<(outs), (ins GPRJALR:$ptr, i32imm:$type), []>, Sched<[]>;
}

/// Simple optimization
def : Pat<(XLenVT (add GPR:$rs1, immop_oneuse<AddiPair>:$rs2)),
          (ADDI (XLenVT (ADDI GPR:$rs1, (AddiPairImmLarge imm:$rs2))),
                (AddiPairImmSmall imm:$rs2))>;

def negImm : ComplexPattern<i64, 1, "selectNegImm", [], [], 0>;

let Predicates = [IsRV64] in {
// Select W instructions if only the lower 32-bits of the result are used.
def : Pat<(binop_allwusers<add> GPR:$rs1, immop_oneuse<AddiPair>:$rs2),
          (ADDIW (i64 (ADDIW GPR:$rs1, (AddiPairImmLarge imm:$rs2))),
                 (AddiPairImmSmall imm:$rs2))>;

// Select SUB if the negated constant is cheaper to materialize.
def : Pat<(i64 (add GPR:$rs1, negImm:$rs2)), (SUB GPR:$rs1, negImm:$rs2)>;
}

//===----------------------------------------------------------------------===//
// Zihintpause
//===----------------------------------------------------------------------===//

// Zihintpause
let Predicates = [HasStdExtZihintpause] in
def : Pat<(int_capstone_pause), (FENCE 0x1, 0x0)>;

//===----------------------------------------------------------------------===//
// Capstone Core Instructions (128-bit Capabilities)
//===----------------------------------------------------------------------===//

// LDC: Capability Load 128-bit
let hasSideEffects = 0, mayLoad = 1, mayStore = 0 in
def LDC : RVInstI<0b011, OPC_CAP_OP, (outs GPCR:$rd),
                  (ins GPCRMem:$rs1, simm12_i64_op:$imm12),
                  "ldc", "$rd, ${imm12}(${rs1})">;

// STC: Capability Store 128-bit
let hasSideEffects = 0, mayLoad = 0, mayStore = 1 in
def STC : RVInstS<0b100, OPC_CAP_OP, (outs),
                  (ins GPCR:$rs2, GPCRMem:$rs1, simm12_i64_op:$imm12),
                  "stc", "$rs2, ${imm12}(${rs1})">;

// No LdPat/StPat for LDC/STC. They are selected in CapstoneDAGToDAGISel::
// selectLDC_STC, which has to pick between LDC/LD/SD/SW/SH/SB by memory VT and
// fold the displacement itself. The patterns that used to sit here produced
// NOTHING -- `Capstone::LDC` never appeared in the generated matcher at all --
// because LdPat types its base operand XLenVT, which a capability is not.

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in {
// CIncOffset (Register form): increment the cursor of a capability
// by a given amount (offset): ptr = ptr + rs2
def CIncOffset : RVInstR<0b0001100, 0b001, OPC_CAP_OP, (outs GPCR:$rd),
                         (ins GPCR:$rs1, GPR:$rs2),
                         "cincoffset", "$rd, $rs1, $rs2">;

// CIncOffsetImm (Immediate form): increment the cursor of a capability
// by a given amount (offset):  ptr = ptr + imm
def CIncOffsetImm : RVInstI<0b010, OPC_CAP_OP, (outs GPCR:$rd),
                            (ins GPCR:$rs1, simm12_i64_op:$imm12),
                            "cincoffsetimm", "$rd, $rs1, $imm12">;
}

// LCC: Load Capability Contents (Field Query)
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def LCC : RVInstRI<0b0000100, 0b001, OPC_CAP_OP,
                   (outs GPR:$rd), // Result: integer
                   // Input: Capability + 5-bit field specifier
                   (ins GPCR:$rs1, uimm5_i64:$imm5),
                   "lcc", "$rd, $rs1, $imm5">;

// Mappings for LCC fields (Table 8 from Spec)
// 0: valid, 1: type, 2: cursor, 3: base, 4: end, 5: perms
// get_tag, get_type, get_cursor, get_base, get_end, get_perm
// Field 1 answers cap_type-1, so a NON-capability reads 7 (NOT_CAP(0)-1 wraps in 3 bits).
// The five LCC field reads are selected in CapstoneDAGToDAGISel::selectLCCField.
// They cannot be patterns: the intrinsics take llvm_anyptr_ty, and TableGen
// cannot reconcile iPTRAny with a capability value type.

// SHRINK: Capability bounds narrowing
// rd = shrink(cap_in, base, end)
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Constraints = "$rd = $cap_in" in
def SHRINK : RVInstR<0b0000001, 0b001, OPC_CAP_OP, (outs GPCR:$rd),
                     (ins GPCR:$cap_in, GPR:$rs1, GPR:$rs2),
                     "shrink", "$rd, $rs1, $rs2">;

// SHRINKTO: narrow a capability's bounds to [cursor, cursor + imm) (QEMU's
// helper_csshrinkto and the RTL decoder: OpcodeCustom2, funct3 000, I-type).
// The source must lie within its own bounds and cursor + imm must not pass
// its end, or it traps (ILLEGAL_OPERAND_VALUE). Bitstreams up to C.5a end the
// result one byte short (capstone_flu_unit.anvil SHRINKTO: rd_end = inc - 1),
// which -capstone-shrinkto-end-adjust compensates.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def SHRINKTO : RVInstI<0b000, OPC_CAP_OP, (outs GPCR:$rd),
                       (ins GPCR:$rs1, simm12_i64_op:$imm12),
                       "shrinkto", "$rd, $rs1, $imm12">;

// MOVC: Move Capability.
// Used to copy capabilities between GPRs preserving the Tag bit.
// Format: R-type, but rs2 is unused (must be 0).
//
// C-46 -- THE MODEL BELOW IS KNOWINGLY INCOMPLETE. On silicon this instruction
// CONSUMES its source (nulls rs1), and nothing here says so: hasSideEffects=0,
// $rs1 is a pure USE, and $rd is not tied to it. The honest model would be
// hasSideEffects=1, which pessimises EVERY capability copy to insure a hazard no
// current build can reach; that trade is the lead's and has not been taken.
//
// Do NOT "fix" this by tying $rd to $rs1 the way PseudoINIT and PseudoSEAL do.
// Those are codegen pseudos where the tie IS the semantics. MOVC is the register
// COPY primitive -- copyPhysReg builds it precisely when the registers DIFFER --
// so tying them would break every capability copy, C-14's fix first.
//
// WHAT ACTUALLY KEEPS IT INERT -- corrected 2026-09-10 after an adversarial audit REFUTED the
// two reasons previously recorded here. Both were wrong, and the wrong version had been merged.
//   1. NOT A COPY, and this is the load-bearing one. isCopyInstrImpl opens with
//      `if (MI.isMoveReg())`, and MOVC is not isMoveReg, which is the ONLY thing stopping
//      MachineCopyPropagation from treating it as an ordinary register copy -- deleting
//      "redundant" ones and forwarding uses across a source the hardware has already nulled.
//      PINNED by test/CodeGen/Capstone/c46-movc-not-a-copy.mir, which carries its own positive
//      control and was demonstrated to fail when the flag is set.
//   2. NO POST-RA SCHEDULER. TunePostRAScheduler ships only with named cores and nothing here
//      passes -mcpu, so selecting a tuned -mcpu turns it on. This one survived the audit.
//
// RETRACTED, because leaving the reasoning wrong is worse than leaving it thin:
//   - "MachineCopyPropagation has already run by the time MOVC exists" is FALSE. A third MCP
//     instance runs AFTER ExpandPostRAPseudos -- TargetPassConfig adds ExpandPostRAPseudos and
//     then addPreEmitPass, and CapstoneTargetMachine's addPreEmitPass adds
//     createMachineCopyPropagationPass(true), enabled by default. That pass holds MOVCs.
//     The evidence for the old claim could not have shown otherwise: with isMoveReg unset,
//     `-debug-only=machine-cp` never PRINTS a MOVC, so its absence from that log is what you
//     see whether the pass holds one or not. A check that cannot separate the two hypotheses.
//   - "the machine outliner is not opted in" is FALSE. CapstoneTargetMachine.cpp calls
//     setMachineOutliner(true) and setSupportsDefaultOutlining(true); the outliner is in the
//     -O2 pipeline already, and getOutliningTypeImpl has no MOVC exclusion.
//
// So the exposure is larger than was recorded: a live copy-propagation pass and a live
// outliner, both reasoning about an instruction whose source-destroying write is invisible to
// them. What bounds it is that they can only hurt when a read of the source OUTLIVES the movc,
// which is the case C-32 owns.
//
// Since 2026-09-25 that case is closed at the end of the pipeline, not here: CapstoneLiveSourceCopy
// runs after the last MCP and rewrites every MOVC whose source is still read as STC+LDC through a
// stack slot, and a CheckOnly instance after MakeCompressible fails the build if one survives. The
// outliner runs later still and only moves instructions, so the MOVCs it sees already have dead
// sources. Since 2026-11-20 MOVC is also hasSideEffects (C-46): nothing then deletes or moves the
// MOVC itself. That does not order a later read of the source after it; the rewrite above does.
// +movc-keeps-integer-source disables the rewrite for a bitstream whose MOVC keeps untagged sources.
let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in
def MOVC : RVInstR<0b0001010, 0b001, OPC_CAP_OP, (outs GPCR:$rd), (ins GPCR:$rs1),
                   "movc", "$rd, $rs1"> {
  let rs2 = 0;
}

//===----------------------------------------------------------------------===//
// Truncation and Subregister extraction
//===----------------------------------------------------------------------===//

// Reading a capability's address is EXTRACT_SUBREG on sub_cap_addr, selected in
// CapstoneISelDAGToDAG. It needs no instruction: X is the low half of C.

// THE CURSOR IS READ WITH A PLAIN INTEGER MOVE, NOT `lcc rd, rs, 2`.
//
// `lcc` selector 2 is NOT TOTAL: it traps on an untagged operand, and a NULL
// pointer is untagged. So every address read through it was a trap waiting for
// a null, which is what C-19 was -- DAGCombiner folds `if (p != 0 || q != 0)`
// into `(addr(p) | addr(q)) != 0`, both operands got `lcc`, and the first null
// argument killed the SQLite domain at entry.
//
// Reading the register with an ordinary integer instruction yields the SAME
// value and cannot trap. Confirmed on both implementations, which have
// disagreed before:
//   RTL  -- for an ALU op the metadata shadow is not even read
//           (issue_read_operands.sv:298 keys `not_capstone` off the OPCODE;
//           :1653,1656-1657 force cap_raddr to 0), and the flat regfile slot
//           holds the cursor (ex_stage.sv:463-479 commits cap_result.cursor).
//           lcc really does trap: capstone_dyn_unit.anvil:195-198 raises
//           UNEXPECTED_OPERAND for cap_type == NOT_CAP on any selector but 1.
//   QEMU -- get_gpr reads gpr[i].val, whose `scalar` member aliases
//           cap.bounds.cursor (cap.h:59-63,79-83); helper_cslcc asserts the tag.
//
// The READ path is what the above establishes. The WRITE path is where the two
// could still have diverged, and it was checked separately rather than assumed:
// QEMU's gen_set_gpr clears the tag on every integer write, whereas in RTL the
// metadata shadow's write-enable is gated on cap_result.valid, which is 0 for a
// plain ALU op -- so the shadow might have been left STALE, and an integer
// produced by this `mv` would still have looked like a capability to any
// consumer that checks cap_type. That is REFUTED by simulation, not by reading:
// verif/tests/custom/capstone/alu-write-clears-shadow.S feeds such a register to
// CINCOFFSET, whose rs2 check is exactly that question, and it does NOT trap --
// while the same test's live-capability arm DOES, so the check is proven able to
// fire. See the test for the three-arm layout.
//
// The INTRINSIC is kept rather than lowering straight to an ISD::TRUNCATE,
// because it is also a DAGCombine BARRIER. With a plain truncate, the combiner
// folds `zext(op(trunc a, trunc b))` back into `and i128`, which is re-lowered,
// which folds again -- cap-i128-and-capability-mask.ll hangs. That test's own
// comment already warned the combiner rebuilds this shape.
//
// PseudoTRUNC_CAP: read a capability's address into an integer register with an
// INTEGER WRITE (`addi rd, rs, 0`), never with a bare sub-register copy. The value
// is the same either way -- X is the low half of C -- but a copy coalesces away
// and leaves the consumer reading the capability's own register, whose metadata
// shadow is still tagged; RTL raises UNEXPECTED_OPERAND when such a register is
// the rs2 of cincoffset/scc or an rs of shrink, QEMU does not check (C-31). An
// integer writeback clears the shadow on the RTL: the metadata regfile is written
// with the GPR write enable and gets '0 whenever the result is not a capability
// (commit_stage.sv:279, issue_read_operands.sv:1900,1943 -- NOT cap_we, which is
// the second port), shown for lui/addi by alu-write-clears-shadow.S and
// cincoffset-stale-metadata.S, and for the exact shape emitted here --
// `addi a5, a5, 0` with a5 a live tagged capability and the cincoffset next --
// by ARM D of alu-write-clears-shadow.S (RTL lane, 2026-09-05: no trap, with the
// file's positive control still firing). Every c128 -> i64 truncate
// selects to this pseudo (CapstoneISelDAGToDAG, the ISD::TRUNCATE case), as
// does cap_get_cursor below. It stays a pseudo until MC lowering because
// MachineCopyPropagation (UseCopyInstr, CapstoneTargetMachine addPreEmitPass)
// treats `addi rd, rs, 0` as a copy and DELETES it when rd == rs -- measured by
// the claim-auditor with a matched pair on 2026-09-05.

let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def PseudoTRUNC_CAP : Pseudo<(outs GPR:$rd), (ins GPR:$rs), []>,
                      PseudoInstExpansion<(ADDI GPR:$rd, GPR:$rs, 0)>;

// PseudoBRIDGE_CAP: the other direction -- an INTEGER becomes an UNTAGGED
// capability (`inttoptr`). It is the mirror of PseudoTRUNC_CAP above and exists
// for C-32, the lead's design A (2026-09-15).
//
// WHY A PSEUDO AND NOT THE BARE INSERT_SUBREG IT REPLACES. The lowering used to
// emit `getTargetInsertSubreg(sub_cap_addr, undef c128, addr)`. That is a
// sub-register write into an UNDEF capability, and register allocation is free to
// COPY the result -- which, for a GPCR, is `movc`. The RTL's movc writes cnull to
// any source that is not a NONLIN capability, so copying a bridged integer whose
// source is read afterwards LOSES THE SOURCE on silicon while QEMU keeps it
// (Q-04). Observed live in the Sublet port's setupLookaside at -O2.
//
// As a rematerializable pseudo the value is instead RE-BRIDGED at each use, so no
// capability copy of it is ever created and the integer stays in an integer
// register. It expands to the same `ADDI` on $rd's sub_cap_addr that
// copyPhysReg's GPR->GPCR arm already emits, which clears the tag as a side
// effect -- exactly what inttoptr means.
//
// IT EXPANDS LATE, IN CapstoneExpandPseudoInsts (addPreEmitPass2), NOT IN
// CapstonePostRAExpandPseudo (addPreSched2), and that is load-bearing: when
// regalloc gives $rd the capability whose address half IS $rs, the expansion is
// `addi rs, rs, 0`, and MachineCopyPropagation -- added by addPreEmitPass at -O2
// with UseCopyInstr -- DELETES `addi rd, rs, 0` when rd == rs. That write is not
// redundant: it is what clears the metadata shadow on the RTL (C-31, and the same
// reason PseudoTRUNC_CAP stays a pseudo until MC lowering). Expanding after
// addPreEmitPass puts it out of that pass's reach.
//
// PseudoInstExpansion cannot be used here: it maps operands 1:1 and cannot write
// a sub-register, hence the manual expansion.
//
// THE TWO REMAT FLAGS ARE LOAD-BEARING, MEASURED, NOT ASSUMED. Dropping both and
// rebuilding brings the defect straight back -- bridged_copied_live returns to
// `movc a0, s0` twice around the call instead of `mv`. That is the mutation
// control for this pseudo, and c32-movc-untagged-live.ll's `mv` lines are what
// fail when it is run.
//
// WHAT IS *NOT* NEEDED, recorded so it is not re-added on the strength of
// plausible reasoning: an override in CapstoneInstrInfo::isReallyTriviallyRe-
// MaterializableImpl for this opcode. The generic check refuses any instruction
// with a virtual-register use ("Don't allow any virtual-register uses",
// TargetInstrInfo.cpp), and this pseudo HAS one, so an override looks obviously
// required. It is not: one was written, and building the -O2 SQLite silicon image
// with and without it produced BYTE-IDENTICAL output, sha256 a1f8f209..., 1.2 MB
// of real code. Whatever consumes isAsCheapAsAMove here does not route through
// that hook. An override was therefore removed rather than shipped with a comment
// asserting a mechanism that does not run.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 4,
    isReMaterializable = 1, isAsCheapAsAMove = 1 in
def PseudoBRIDGE_CAP : Pseudo<(outs GPCR:$rd), (ins GPR:$rs), []>;

// PseudoSetAddr: llvm.capstone.cap.set.address, the address replacement behind
// __intcap arithmetic. CapstoneSetAddressExpand turns it, before register
// allocation, into a dispatch on the operand's type:
//     lcc  t, cap, 1            ; total: an untagged operand answers 7
//     addi t, t, -1             ; NONLIN answers 1
//     bnez t, bridge
//     scc  rd, cap, addr        ; NONLIN: keep the authority, move the cursor
//     j    done
//   bridge:
//     rd = PseudoBRIDGE_CAP addr ; otherwise: an untagged value, the address
// so the scc never sees an operand it traps on (a sealed or uninitialised one;
// an untagged one computes under the CHERI rule, but takes the bridge anyway).
// It stays a pseudo until then so MachineLICM and MachineCSE see one
// side-effect-free instruction; after expansion scc is in
// trapsOnUntaggedOperand, so later code motion keeps it behind its branch (C-66).
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 24 in
def PseudoSetAddr : Pseudo<(outs GPCR:$rd), (ins GPCR:$cap, GPR:$addr), []>;

// THE CURSOR IS READ WITH A PLAIN INTEGER MOVE, NOT `lcc rd, rs, 2`.

// Only the CURSOR has a plain-read equivalent; base/end/perms still need LCC.
def : Pat<(int_capstone_cap_get_cursor GPR:$src), (PseudoTRUNC_CAP GPR:$src)>;

//===----------------------------------------------------------------------===//
// Capability Manipulation Instructions (1)
//===----------------------------------------------------------------------===//

// TIGHTEN: Permission Tightening (RI-Type)
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def TIGHTEN : RVInstRI<0b0000010, 0b001, OPC_CAP_OP, (outs GPCR:$rd),
                       (ins GPCR:$rs1, uimm5_i64:$imm5),
                       "tighten", "$rd, $rs1, $imm5">;

// SCC: Set Cursor Capability (R-Type)
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def SCC : RVInstR<0b0000101, 0b001, OPC_CAP_OP, (outs GPCR:$rd),
                  (ins GPCR:$rs1, GPR:$rs2),
                  "scc", "$rd, $rs1, $rs2">;

// auipcgp rd, imm20 (cap-auipcgp): scc rd, gp, (pc + (imm20 << 12)). U-type in
// custom-1 (0x2b), free in P1's decoder. gp is an implicit source: the result
// carries gp's type, permissions, bounds and node, so no authority is minted.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Uses = [C3],
    Predicates = [HasCapAUIPCGP], DecoderNamespace = "CapAUIPCGP" in
def AUIPCGP : RVInstU<OPC_CUSTOM_1, (outs GPCR:$rd), (ins uimm20_auipc:$imm20),
                      "auipcgp", "$rd, $imm20">, Sched<[WriteIALU]>;

// INIT: Initialization (R-Type)
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def INIT : RVInstR<0b0001001, 0b001, OPC_CAP_OP, (outs GPCR:$rd),
                   (ins GPCR:$rs1, GPR:$rs2),
                   "init", "$rd, $rs1, $rs2">;

// DELIN: Delinearisation
// The spec says: rd = delin(rd). rs1 and rs2 are unused (0).
// We use Tied Operands so the compiler knows it modifies the register in-place.
// hasSideEffects: clears the `linear` flag on the revocation-tree node, so it
// must not be machine-DCE'd or CSE'd away.
let hasSideEffects = 1, mayLoad = 0, mayStore = 0,
    Constraints = "$rd = $cap_in" in
def DELIN : RVInstR<0b0000011, 0b001, OPC_CAP_OP, (outs GPCR:$rd),
                    (ins GPCR:$cap_in),
                    "delin", "$rd"> {
  let rs1 = 0;
  let rs2 = 0;
}

//===----------------------------------------------------------------------===//
// Capability Manipulation Instructions (2)
//===----------------------------------------------------------------------===//

// PseudoCapGlobalBase: materialise a gp-derived, NON-LINEAR capability for a
// global's address. Expands (post-RA) to exactly:
//
//     cincoffset $rd, gp, $rs1     // $rs1 = the symbol offset, a plain scalar
//     delin      $rd               // the derived capability is LINEAR; make it
//                                  // NONLIN so it may be copied
//
// ... with two ABI-dependent substitutions, both in expandCapGlobalBase: under
// the gp-free ABI the base op is SCC rather than CIncOffset (an image-bounded gp
// with cursor 0 is unrepresentable, so the cursor is set absolutely), and under
// the image-gp ABI the DELIN is NOT emitted at all, because that ABI asserts a
// NONLIN gp and `delin` of a non-LINEAR capability raises cause 26 on the RTL
// (C-27; it cost vp2's boot 2). `Size = 8` therefore overestimates by one
// instruction in that configuration, which is the safe direction.
//
// This has to be ONE instruction, not two. The capability that cincoffset
// produces is LINEAR, and the ISA CONSUMES a non-NONLIN source on copy: `movc
// rd, rs1` nulls rs1 (task-005 finding C3). DELIN is a tied in-place op, so
// every DELIN of a value forces the register allocator to insert that copy. If
// the LINEAR cincoffset result is ever left with more than one use -- which is
// exactly what happens once MachineCSE hoists the (pure) cincoffset out of two
// branches while leaving one (side-effecting) DELIN behind in each -- the first
// copy nulls the register and every later use reads a null capability.
//
// Keeping the pair inside one pseudo means no LINEAR value is ever an SSA value
// with multiple uses: the pseudo's operand is a scalar offset and its result is
// already NONLIN, hence freely copyable and freely CSE-able. See
// CapstoneISelDAGToDAG.cpp selectLGA and
// llvm/test/CodeGen/Capstone/global-base-nonlinear.ll.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 8, Uses = [X3] in
def PseudoCapGlobalBase : Pseudo<(outs GPCR:$rd), (ins GPR:$rs1), []>;

// C-56: the base of an extern-weak global under -capstone-image-gp, which may be
// undefined. lld resolves an undefined weak %pcrel_hi/%pcrel_lo pair to an
// absolute 0 (lld/ELF/Arch/RISCV.cpp), so $rs1 is 0 exactly when the symbol is
// undefined. The AsmPrinter emits
//   mv rd, rs1 ; beqz rs1, 1f ; scc rd, gp, rs1 ; [shrinkto rd, rd, size] ; 1:
// so an undefined symbol yields the integer 0, an untagged null, instead of a
// capability with gp's authority and a cursor outside gp's bounds (whose SHRINK
// faults). $size 0 means no SHRINKTO: a function, or an object whose size does
// not fit the immediate. The branch exists only in the emitted code, so no MIR
// pass sees it, and no MIR pass can hoist the SHRINK above the test.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 16, Uses = [X3] in
def PseudoCapWeakGlobal : Pseudo<(outs GPCR:$rd),
                                 (ins GPR:$rs1, simm12_i64_op:$size), []>;

// -capstone-mark-gp-relaxable (CapstoneMergeBaseOffset.cpp,
// foldIntoCapGlobalMemoryOps): a PseudoCapGlobalBase under the image-gp ABI
// whose operand is an auipc's result used by nothing else, and whose result is
// used only as the base of accesses carrying that auipc's %pcrel_lo. $src is
// the auipc's label. It expands to PseudoSCCGpRel: the same `scc $rd, gp,
// $rs1`, plus an R_Capstone_GP_SCC relocation against the label, so that the
// linker can delete the auipc and this scc together and rebase every access on
// gp when the global lies within 2 KiB of __global_pointer$ (lld, --relax-gp).
// Size = 8 as PseudoCapGlobalBase's, so that branch relaxation, and with it the
// code, cannot differ from the unmarked build: the mark adds relocations only.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 8, Uses = [X3] in
def PseudoCapGlobalBaseGpRel : Pseudo<(outs GPCR:$rd),
                                      (ins GPR:$rs1, gp_scc_symbol:$src), []>;

// The MC form: `scc $rd, $rs1, $rs2, %gp_scc(label)`, emitted as SCC with the
// relocation (CapstoneMCCodeEmitter::expandSCCGpRel), like PseudoAddTPRel.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 4, isCodeGenOnly = 0 in
def PseudoSCCGpRel : Pseudo<(outs GPCR:$rd),
                            (ins GPCR:$rs1, GPR:$rs2, gp_scc_symbol:$src), [],
                            "scc", "$rd, $rs1, $rs2, $src">;

// The two together (cap-auipcgp with -capstone-mark-gp-relaxable): a marked
// derivation formed as one auipcgp (CapstoneMergeBaseOffset.cpp, formAUIPCGP).
// `auipcgp $rd, $imm20, $src` is AUIPCGP plus an R_Capstone_GP_SCC relocation
// against its own label, $src (CapstoneMCCodeEmitter::expandAUIPCGPGpRel): the
// same instruction, so the mark again adds relocations only. lld (--relax-gp)
// deletes it when the global lies within 2 KiB of __global_pointer$.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0, Size = 4, Uses = [C3],
    isCodeGenOnly = 0, Predicates = [HasCapAUIPCGP] in
def PseudoAUIPCGPGpRel : Pseudo<(outs GPCR:$rd),
                                (ins uimm20_auipc:$imm20, gp_scc_symbol:$src),
                                [], "auipcgp", "$rd, $imm20, $src">;

// MREV: Create revocation capability
// hasSideEffects: allocates a revocation-tree node and deepens the source's, so
// two MREVs of the same register are not interchangeable with one.
// $rd is GPRNoX0: because MREV now survives even when its result is unused, the
// register allocator would otherwise pick x0, and helper_csmrev writes rd
// unconditionally -- clobbering the hardwired-zero register.
let hasSideEffects = 1, mayLoad = 0, mayStore = 0 in
def MREV : RVInstR<0b0001000, 0b001, OPC_CAP_OP, (outs GPCRNoC0:$rd),
                   (ins GPCR:$rs1), "mrev", "$rd, $rs1"> {
  let rs2 = 0;
}

// SEAL: Seal a capability
let hasSideEffects = 0, mayLoad = 0, mayStore = 0 in
def SEAL : RVInstR<0b0000111, 0b001, OPC_CAP_OP, (outs GPCR:$rd), (ins GPCR:$rs1),
                   "seal", "$rd, $rs1"> {
  let rs2 = 0;
}

// PseudoINIT / PseudoSEAL: the forms CODEGEN emits for cap_init and cap_seal.
// Both instructions CONSUME rs1 (the spec's MOVC step; QEMU nulls it), and the
// RTL's INIT writes the new LINEAR capability to BOTH rs1 and rd when they
// differ (R-25, capstone_flu_unit.anvil:147) -- two live LINEAR capabilities
// over one region, reachable from any C that keeps the source pointer live
// (`init a1, a0, a1` at -O1 and -O2 before 2026-09-05).  Tying rd to rs1 makes
// the result overwrite the consumed source, which is what every implementation
// agrees on; a source that is still live gets a copy first, and on the RTL that
// movc nulls the original -- the honest reading of a program that keeps a
// consumed capability.  The MC instructions above stay untied so hand-written
// `init a1, a0, a2` still assembles.
let hasSideEffects = 0, mayLoad = 0, mayStore = 0,
    Constraints = "$rd = $rs1_in" in {
def PseudoINIT : Pseudo<(outs GPCR:$rd), (ins GPCR:$rs1_in, GPR:$rs2), []>,
                 PseudoInstExpansion<(INIT GPCR:$rd, GPCR:$rd, GPR:$rs2)>;
def PseudoSEAL : Pseudo<(outs GPCR:$rd), (ins GPCR:$rs1_in), []>,
                 PseudoInstExpansion<(SEAL GPCR:$rd, GPCR:$rd)>;
}

// DROP: Invalidate capability locally
let hasSideEffects = 1, mayLoad = 0, mayStore = 0, Constraints = "$rd = $rs1" in
def DROP : RVInstR<0b0001011, 0b001, OPC_CAP_OP, (outs GPCR:$rd), (ins GPCR:$rs1),
                   "drop", "$rs1"> {
  let rs2 = 0;
  let rd = 0; // Don't care field encoded as 0
}

// REVOKE: Revoke capability globally (Memory Sweep)
let hasSideEffects = 1, mayLoad = 1, mayStore = 1, isBarrier = 1,
    Constraints = "$rd = $rs1" in
def REVOKE : RVInstR<0b0000000, 0b001, OPC_CAP_OP, (outs GPCR:$rd),
                     (ins GPCR:$rs1), "revoke", "$rs1"> {
  let rs2 = 0;
  let rd = 0; // Don't care field encoded as 0
}

//===----------------------------------------------------------------------===//
// Domain Crossing, World Switching & CSRs
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Domain Crossing, World Switching & CSRs
//===----------------------------------------------------------------------===//

// What the hardware does across a synchronous domain CALL/RETURN pair, from the
// rtl-oracle pass of 2026-09-05 (RTL capstone_dyn_unit.anvil:250-315 and
// capstone_dom_switcher.anvil; QEMU op_helper.c:1523-1656, capstone_helper.c:190-220;
// spec ctrl-flow-insn.adoc:101-168), which the definitions below encode:
//
//  * CALL rd, rs1: rs1 is the sealed target (consumed: nulled on both), rd is only
//    an INDEX recorded in the sealed-return capability -- on the matching RETURN,
//    x[rd] receives the returned sealed capability; x1 (ra) receives the
//    sealed-return capability at the call. QEMU asserts rd == rs1
//    (op_helper.c:1524), the RTL does not need it; codegen ties them (PseudoDomCall).
//  * NO general register is saved, restored or scrubbed by the hardware: the
//    switch swaps PC and seven privileged CSRs only (same list on both). Every
//    register the caller leaves live is visible to and clobberable by the callee
//    domain. So codegen treats a domain call as preserving NOTHING
//    (getNoPreservedMask) and the reference compiler additionally zeroes every
//    non-argument register before the call and saves/restores ra and gp itself.
//    OPEN (C-36b): this backend does not yet zero non-argument registers or
//    save/restore gp and tp around a domain call; both are reserved registers
//    the allocator cannot spill, so a callee domain that changes them breaks the
//    caller.  sp: the epilogue after the call reloads ra and s0-s11 THROUGH sp,
//    so it depends on the callee domain returning with the caller's sp -- and no
//    convention to that effect exists anywhere in the tree (the only in-tree
//    domain exit, the ladder glue, scrubs sp to 0 before its return).  Open with
//    C-36b, not a documented contract.
//  * RETURN rd, rs1, rs2: rd (a CAPABILITY, the sealed-return cap) is READ from
//    the rd field and nulled; rs1 is an INTEGER, the re-entry PC written into the
//    context; rs2 is an integer used only by the asynchronous form. The table
//    used to encode rd = 0 and type rs1/rs2 as capabilities: x0's capability slot
//    is hard-zero on the RTL, so every compiler-emitted return raised
//    UNEXPECTED_OPERAND, while QEMU took its rd == 0 (trap-return-like) branch.
//    The board-validated glue (start-gp-captable-generic.S: domreturn(t1, t2, x0),
//    t1 = ldc'd capability, t2 = lla address) is the shape this now encodes.
//  * CAPENTER rs1, rs2: the RTL hardwires the destination to a1 (decoder.sv:1287)
//    and QEMU writes a0 and a1 whatever the encoding; QEMU also asserts
//    rs1 != 0 && rs2 != 0 (op_helper.c:1663). Not a domain switch (no PC change,
//    a two-output carve like SPLIT). Encoded with rd = 0, Defs a0/a1; codegen
//    passes the capability in a0 and reads the result from a1.
let hasSideEffects = 1, mayLoad = 1, mayStore = 1, isBarrier = 1 in {
  // CALL: Domain Crossing (the MC form; codegen emits PseudoDomCall below).
  def CAP_CALL : RVInstR<0b0100000, 0b001, OPC_CAP_OP,
                         (outs GPCR:$rd), (ins GPCR:$rs1),
                         "call", "$rd, $rs1"> {
    let rs2 = 0;
  }
  // The form codegen emits: `call a0, a0` -- rd == rs1 (QEMU's assert; the source
  // is consumed anyway) and both fixed to a0, because under a mask that preserves
  // nothing a virtual result has no register the allocator may give it (the
  // instruction that clobbers everything also defines it); a fixed physical
  // result, as for any call's return value, is what the allocator understands.
  // selectCapCall copies the target into a0, adds the no-preserved mask, and
  // reads the result back from a0; ra is defined by the hardware.
  let isCall = 1, Uses = [C10], Defs = [C10, C1] in
  def PseudoDomCall : Pseudo<(outs), (ins), []>,
                      PseudoInstExpansion<(CAP_CALL C10, C10)>;

  let isTerminator = 1 in {
    // RETURN: Domain Return. rd is READ (the sealed-return capability); rs1 the
    // re-entry PC (integer); rs2 the asynchronous form's integer.
    def CAP_RETURN : RVInstR<0b0100001, 0b001, OPC_CAP_OP,
                             (outs), (ins GPCR:$rd, GPR:$rs1, GPR:$rs2),
                             "return", "$rd, $rs1, $rs2"> {
      let isReturn = 1;
    }
  }
  // There is no CAPEXIT. The table defined one (funct7 0b0100011, "capexit")
  // until 2026-09-05; it exists in neither the spec, the RTL (no fu_op member, no
  // .anvil function) nor QEMU (no insn32.decode entry), and would have trapped
  // as ILLEGAL_INSTRUCTION on silicon (C-36).

  // CCSRRW: Capability CSR Read/Write (I-Type format)
  def CCSRRW : RVInstI<0b111, OPC_CAP_OP, (outs GPCR:$rd),
                       (ins csr_sysreg:$imm12, GPCR:$rs1),
                       "ccsrrw", "$rd, $imm12, $rs1">;
}

// CAPENTER: Enter Secure World. funct7 is 0b0001101 -- what capstone-ariane's
// decoder.sv:1285 and capstone-qemu's insn32.decode:980 decode. The table carried
// 0b0100010 until 2026-09-05 (C-36), an encoding neither implementation
// recognises. The destination is fixed by both implementations (see the block
// comment above), so rd is encoded 0 and a0/a1 are the defs.
let hasSideEffects = 1, mayLoad = 0, mayStore = 0, Defs = [C10, C11] in
def CAPENTER : RVInstR<0b0001101, 0b001, OPC_CAP_OP,
                       (outs), (ins GPCR:$rs1, GPR:$rs2),
                       "capenter", "$rs1, $rs2"> {
  let rd = 0;
}

//===----------------------------------------------------------------------===//
// Standard extensions
//===----------------------------------------------------------------------===//

// Multiply and Division
include "CapstoneInstrInfoM.td"

// Atomic
include "CapstoneInstrInfoA.td"
include "CapstoneInstrInfoZa.td"
include "CapstoneInstrInfoZalasr.td"

// Integer
include "CapstoneInstrInfoZimop.td"
include "CapstoneInstrInfoZicbo.td"
include "CapstoneInstrInfoZicond.td"
include "CapstoneInstrInfoZilsd.td"
include "CapstoneInstrInfoZibi.td"

// Scalar FP
include "CapstoneInstrInfoF.td"
include "CapstoneInstrInfoD.td"
include "CapstoneInstrInfoQ.td"
include "CapstoneInstrInfoZfh.td"
include "CapstoneInstrInfoZfbfmin.td"
include "CapstoneInstrInfoZfa.td"

// Scalar bitmanip and cryptography
include "CapstoneInstrInfoZb.td"
include "CapstoneInstrInfoZk.td"

// Vector
include "CapstoneInstrInfoV.td"
include "CapstoneInstrInfoZvk.td"
include "CapstoneInstrInfoZvqdotq.td"

// Packed SIMD
include "CapstoneInstrInfoP.td"

// Compressed
include "CapstoneInstrInfoC.td"
include "CapstoneInstrInfoZc.td"
include "CapstoneInstrInfoZcmop.td"
include "CapstoneInstrInfoZclsd.td"

// Control Flow Integriy, this requires Zimop/Zcmop
include "CapstoneInstrInfoZicfiss.td"

// Short Forward Branch
include "CapstoneInstrInfoSFB.td"

//===----------------------------------------------------------------------===//
// Vendor extensions
//===----------------------------------------------------------------------===//

include "CapstoneInstrInfoXVentana.td"
include "CapstoneInstrInfoXTHead.td"
include "CapstoneInstrInfoXSf.td"
include "CapstoneInstrInfoXSfmm.td"
include "CapstoneInstrInfoXCV.td"
include "CapstoneInstrInfoXwch.td"
include "CapstoneInstrInfoXqci.td"
include "CapstoneInstrInfoXqccmp.td"
include "CapstoneInstrInfoXMips.td"
include "CapstoneInstrInfoXRivos.td"
include "CapstoneInstrInfoXAndes.td"
include "CapstoneInstrInfoXSpacemiT.td"

//===----------------------------------------------------------------------===//
// Global ISel
//===----------------------------------------------------------------------===//

include "CapstoneInstrGISel.td"
