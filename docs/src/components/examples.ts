// The cards of the example gallery, in reading order: by increasing dimension. The pages are made from examples/gallery by make.jl.
export interface Example {
  id: string
  title: string
  story: string
  introduces: string
  facts: string[]
}

export const examples: Example[] = [
  {
    id: 'two-spins',
    title: 'A CNOT on two spins',
    story: 'An electron drives a nucleus that it can only reach through their coupling.',
    introduces: 'a named Hamiltonian, a disk constraint on the controls.',
    facts: ['dimension 4', '2 controls', 'gate', 'disk'],
  },
  {
    id: 'minimum-time',
    title: 'A transfer in minimum time',
    story: 'How fast can an excitation cross a chain of three spins?',
    introduces: 'a free final time as the cost, the infidelity as a constraint.',
    facts: ['dimension 8', '6 controls', 'minimum time', '3 disks'],
  },
  {
    id: 'transmons',
    title: 'An entangled state of two transmons',
    story: 'From the ground state to a Bell state, with little leakage on the way.',
    introduces: 'a state in place of a gate, a constraint on the state at a given time.',
    facts: ['dimension 9', '4 controls', 'state'],
  },
  {
    id: 'nv-centre',
    title: 'A gate on an NV centre',
    story: 'An electron spin of dimension 3 and two nuclear spins.',
    introduces: 'sites of different dimensions, a target computed by propagation.',
    facts: ['dimension 12', '2 controls', 'gate'],
  },
  {
    id: 'detuning',
    title: 'A gate with two parameters to optimise',
    story: 'The detuning and the phase of the target are found with the controls, with two nuclei, then seven.',
    introduces: 'a variable, a cost that depends on it.',
    facts: ['dimension 12, then 384', '2 controls', '2 parameters', 'gate'],
  },
  {
    id: 'heisenberg',
    title: 'A Heisenberg chain',
    story: 'Four coupled spins, each with two controls; then ten, with the same lines.',
    introduces: 'named sums over the sites, a target value of the cost.',
    facts: ['dimension 16, then 1024', '8 controls, then 20', 'gate'],
  },
  {
    id: 'multi-nvc',
    title: 'Two coupled NV centres',
    story: 'Two electron spins, each with its nuclear spin, driven by the same pair of global controls.',
    introduces: 'four sites of dimensions 3 and 2, controls shared by two sites, a coupling between the electrons.',
    facts: ['dimension 36', '2 controls', 'gate', 'disk'],
  },
  {
    id: 'cavity',
    title: 'A transmon and a cavity',
    story: 'A gate on both, with a drive on the transmon only.',
    introduces: 'operators of your own, on sites of 4 and 12 levels.',
    facts: ['dimension 48', '2 controls', 'gate', 'disk'],
  },
  {
    id: 'ground-state',
    title: 'The lowest energy of a spin chain',
    story: 'Six spins, then ten, are driven towards the ground state of their coupling, in a short time and without a target.',
    introduces: 'an energy as the cost, one disk per site.',
    facts: ['dimension 64, then 1024', '12 controls, then 20', 'energy', 'a disk per spin'],
  },
  {
    id: 'eight-spins',
    title: 'A gate on eight spins',
    story: 'An Ising chain of eight spins, each with two controls: a gate of size 256 × 256.',
    introduces: 'many controls on a large system, where a gate is worth the GPU.',
    facts: ['dimension 256', '16 controls', 'gate'],
  },
  {
    id: 'large-register',
    title: 'A large register',
    story: 'An electron and eight nuclear spins: a gate of size 768 × 768.',
    introduces: 'the GPU, where it matters most.',
    facts: ['dimension 768', '2 controls', 'gate', 'GPU'],
  },
  {
    id: 'transmon-chain',
    title: 'A gate on five transmons',
    story: 'A chain of five transmons with four levels each, all driven: a gate of size 1024 × 1024.',
    introduces: 'the largest system of the gallery, sums of products of ladder operators.',
    facts: ['dimension 1024', '10 controls', 'gate', 'GPU'],
  },
  {
    id: 'hadamard',
    title: 'A Hadamard transform on ten qubits',
    story: 'A Hadamard gate on every qubit of a chain whose coupling is always on.',
    introduces: 'a large target known in advance, not made by known controls; a solve that stops short of its goal.',
    facts: ['dimension 1024', '20 controls', 'gate', 'GPU'],
  },
]
