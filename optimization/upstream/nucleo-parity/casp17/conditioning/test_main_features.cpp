// Compile with -I <integrated checkout>/cpp/featurise and C++17. No weights or GPU.
#include "nucleo_cond.h"

#include <cassert>
#include <iostream>

static void authorNumbers() {
  const std::string fields = R"(loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.pdbx_PDB_model_num
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
)";
  // Preserve the prime in an unquoted C1'. A numeric insertion code
  // must not become a trailing digit in the author's residue number.
  const std::string cif = "data_T\n" + fields + R"(ATOM C1' A A 1 42 3 ? 1 2 3
ATOM C1' G A 2 43 ? 2 7 7 7
ATOM "C1'" G A 2 43 ? 1 4 5 6
#
)" + fields + R"(ATOM C1' A A 4 45 ? 2 7 7 7
HETATM C1' C A 5 46 . 1 0 0 0
#
)";
  const auto atoms = lf::parseCifAtoms(cif);
  assert(atoms.size() == 3 && atoms[0].number == "423" && atoms[0].authSeq == 42);
  const auto rna = lf::rnaTemplatePositions(cif);
  assert(rna.c1.size() == 2 && rna.c1.at("A:42")[0] == 1 && rna.c1.at("A:43")[0] == 4);
}

static void namedAtoms() {
  lf::Batch b;
  b.tokens = b.dense = 2;
  b.chains = {"A"};
  b.chainKinds = {"rna"};
  b.asymId = {1, 2};
  b.residueIndex = {1, 1};
  b.refMask = {1, 0, 1, 0};
  b.refAtomNameChars.resize(16);
  lf::writeAtomName(b.refAtomNameChars, 0, "C1'", 6, false);
  lf::writeAtomName(b.refAtomNameChars, 1, "N9", 7, false);
  lf::writeAtomName(b.refAtomNameChars, 2, "ABCD", 6, false);
  b.ligandSpans.push_back({1, 1, "X", {}, {"ABCD1"}});
  auto accepts = [&](const std::string& a, const std::string& c) {
    lf::NucleoInput input;
    input.contacts.push_back({{0, 1, true, a}, {1, 1, true, c}, -1.0});
    try {
      lf::nucleoContactMap(b, input);
    } catch (const std::runtime_error& error) {
      if (std::string(error.what()).find("names no token") == std::string::npos) throw;
      return false;
    }
    return b.contactMap[1] == -1 && b.contactMap[2] == -1 && b.contactMapMask[1] == 1;
  };
  assert(accepts("C1'", "ABCD1"));
  assert(!accepts("N9", "ABCD1"));   // masked polymer atom
  assert(!accepts("C1'", "ABCD"));   // truncated ligand name
}

int main() {
  authorNumbers();
  namedAtoms();
  std::cout << "Current C++ contact and mmCIF checks passed\n";
}
