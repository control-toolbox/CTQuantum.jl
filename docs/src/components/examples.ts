// The cards of the example gallery, in reading order. The pages are made from examples/gallery by make.jl.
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
    introduces: 'a constraint on the controls at all times.',
    facts: ['dimension 4', '2 controls', 'gate'],
  },
  {
    id: 'nv-centre',
    title: 'A gate on an NV centre',
    story: 'An electron spin of dimension 3 and two nuclear spins.',
    introduces: 'sites of different dimensions, a target computed by propagation.',
    facts: ['dimension 12', '2 controls', 'gate'],
  },
  {
    id: 'transmons',
    title: 'An entangled state of two transmons',
    story: 'From the ground state to a Bell state, with little leakage on the way.',
    introduces: 'a state in place of a gate, a constraint on the state at a given time.',
    facts: ['dimension 9', '4 controls', 'state'],
  },
  {
    id: 'detuning',
    title: 'A gate with two parameters to optimise',
    story: 'The detuning and the phase of the target are found with the controls.',
    introduces: 'a variable, a cost that depends on it.',
    facts: ['dimension 12', '2 controls', '2 parameters', 'gate'],
  },
  {
    id: 'large-register',
    title: 'A large register',
    story: 'An electron and eight nuclear spins: a gate of size 768 × 768.',
    introduces: 'the GPU, where it matters most.',
    facts: ['dimension 768', '2 controls', 'gate', 'GPU'],
  },
  {
    id: 'heisenberg',
    title: 'A Heisenberg chain',
    story: 'Four coupled spins, each with two controls.',
    introduces: 'sums over the sites, a target value of the cost.',
    facts: ['dimension 16', '8 controls', 'gate'],
  },
]
