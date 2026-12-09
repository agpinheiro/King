//! Retratos do estado recorrente ao longo do prompt, na RAM pinned: um a cada `every` tokens do prefill
//! (KING_CACHE_EVERY), ate o teto de RAM (KING_CACHE_MIB). Um prompt que diverge do anterior no meio volta do retrato mais
//! perto antes da divergencia em vez do zero. O KV nao e copiado (e indexado por posicao): os retratos guardados sao sempre
//! prefixos do que esta no KV, e quem nao e prefixo do prompt novo sai (o KV dele vai ser sobrescrito).

use king_model::forward::{Model, Snapshot};

pub struct Ckpts {
    every: usize,
    max: usize,
    /// Em ordem de `tokens.len()`.
    v: Vec<Snapshot>,
    /// Buffers dos que sairam, para o proximo retrato nao alocar.
    free: Vec<Snapshot>,
}

impl Ckpts {
    /// `max` = 0 desliga.
    pub fn new(every: usize, max: usize) -> Self { Self { every: every.max(1), max, v: vec![], free: vec![] } }

    pub fn len(&self) -> usize { self.v.len() }

    /// O mais longo que passa em `ok`.
    pub fn best(&self, ok: impl Fn(&Snapshot) -> bool) -> Option<&Snapshot> { self.v.iter().rev().find(|s| ok(s)) }

    /// Fica so com os que passam em `ok`.
    pub fn keep(&mut self, ok: impl Fn(&Snapshot) -> bool) {
        let (v, out): (Vec<_>, Vec<_>) = std::mem::take(&mut self.v).into_iter().partition(|s| ok(s));
        self.v = v;
        self.free.extend(out);
    }

    pub fn clear(&mut self) { self.keep(|_| false); }

    /// No fim de um bloco do prefill, com `n` tokens no estado: um retrato se ja passou `every` tokens do ultimo.
    pub fn at(&mut self, m: &Model, n: usize) -> Result<(), String> {
        if self.max == 0 || n < self.v.last().map_or(0, |s| s.tokens.len()) + self.every { return Ok(()); }
        let mut s = self.free.pop();
        m.save_state_to(&mut s, true)?;
        self.v.push(s.unwrap());
        if self.v.len() > self.max {
            let i = thin(&self.v.iter().map(|s| s.tokens.len()).collect::<Vec<_>>());
            self.free.push(self.v.remove(i));
        }
        Ok(())
    }
}

/// Qual retrato sai quando passa do teto: o que deixa o menor buraco entre os vizinhos (o ultimo fica). `lens` em ordem,
/// ao menos dois.
fn thin(lens: &[usize]) -> usize {
    (0..lens.len() - 1).min_by_key(|&i| lens[i + 1] - if i == 0 { 0 } else { lens[i - 1] }).unwrap()
}

#[cfg(test)]
mod tests {
    use super::thin;

    #[test]
    fn thin_keeps_the_spacing_even() {
        // espaco uniforme: sai o primeiro empate (o buraco fica 2x em um ponto so)
        assert_eq!(thin(&[4, 8, 12, 16]), 0);
        // o que esta colado no vizinho sai antes
        assert_eq!(thin(&[4, 8, 9, 16]), 1);
        assert_eq!(thin(&[4, 5, 12, 16]), 0);
        // o ultimo nunca sai
        assert_eq!(thin(&[4, 15, 16]), 1);
        assert_eq!(thin(&[4, 16]), 0);
    }
}
