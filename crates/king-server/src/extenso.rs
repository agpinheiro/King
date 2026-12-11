//! A fala em portugues por extenso, antes do TTS: o Libra le mal digitos com separador, simbolos e abreviacoes ("1.234",
//! "R$ 10,50", "14h30", "05/03", "98765-4321", "kg", "Dra."). Numeros saem com o genero da palavra seguinte ("duas
//! pessoas", "duzentas horas"); decimais, milhares, dinheiro, porcentagem, horas, datas, telefones, intervalos, versoes,
//! ordinais, unidades depois de numero e as abreviacoes comuns. O resto do texto passa igual.

const UNITS: [&str; 20] = ["zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze",
                           "treze", "catorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove"];
const TENS: [&str; 10] = ["", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"];
const HUNDREDS: [&str; 10] = ["", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos",
                              "oitocentos", "novecentos"];
const ORD_U: [&str; 10] = ["", "primeiro", "segundo", "terceiro", "quarto", "quinto", "sexto", "sétimo", "oitavo", "nono"];
const ORD_T: [&str; 10] = ["", "décimo", "vigésimo", "trigésimo", "quadragésimo", "quinquagésimo", "sexagésimo", "septuagésimo",
                           "octogésimo", "nonagésimo"];
const ORD_H: [&str; 10] = ["", "centésimo", "ducentésimo", "tricentésimo", "quadringentésimo", "quingentésimo", "sexcentésimo",
                           "septingentésimo", "octingentésimo", "noningentésimo"];
const MONTHS: [&str; 12] = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro",
                            "novembro", "dezembro"];

/// Unidades depois de um numero: simbolo, singular, plural e se e feminina. As maiores primeiro (`km/h` antes de `km`).
const MEASURES: [(&str, &str, &str, bool); 27] = [
    ("km/h", "quilômetro por hora", "quilômetros por hora", false), ("°C", "grau Celsius", "graus Celsius", false),
    ("GHz", "gigahertz", "gigahertz", false), ("MHz", "megahertz", "megahertz", false), ("kHz", "quilohertz", "quilohertz", false),
    ("Hz", "hertz", "hertz", false), ("km", "quilômetro", "quilômetros", false), ("cm", "centímetro", "centímetros", false),
    ("mm", "milímetro", "milímetros", false), ("kg", "quilo", "quilos", false), ("mg", "miligrama", "miligramas", false),
    ("ml", "mililitro", "mililitros", false), ("mL", "mililitro", "mililitros", false), ("min", "minuto", "minutos", false),
    ("ms", "milissegundo", "milissegundos", false), ("GB", "gigabyte", "gigabytes", false), ("MB", "megabyte", "megabytes", false),
    ("KB", "quilobyte", "quilobytes", false), ("kB", "quilobyte", "quilobytes", false), ("TB", "terabyte", "terabytes", false),
    ("kW", "quilowatt", "quilowatts", false), ("W", "watt", "watts", false), ("g", "grama", "gramas", false),
    ("m", "metro", "metros", false), ("h", "hora", "horas", true), ("s", "segundo", "segundos", false), ("°", "grau", "graus", false),
];

/// Abreviacoes; `etc.` no fim da frase guarda o ponto.
const ABBREV: [(&str, &str); 27] = [
    ("Srta.", "senhorita"), ("Sra.", "senhora"), ("Sr.", "senhor"), ("Dras.", "doutoras"), ("Dra.", "doutora"), ("Drs.", "doutores"),
    ("Dr.", "doutor"), ("Profa.", "professora"), ("Prof.", "professor"), ("p.ex.", "por exemplo"), ("ex.", "por exemplo"),
    ("Ex.", "Por exemplo"), ("etc.", "etcétera"), ("vs.", "versus"), ("n.º", "número"), ("nº", "número"), ("Nº", "número"),
    ("n°", "número"), ("aprox.", "aproximadamente"), ("págs.", "páginas"), ("pág.", "página"), ("tel.", "telefone"),
    ("obs.", "observação"), ("Obs.", "Observação"), ("a.C.", "antes de Cristo"), ("d.C.", "depois de Cristo"), ("Av.", "Avenida"),
];

/// Moedas antes do valor: simbolo, singular, plural, feminina.
const MONEY: [(&str, &str, &str, bool); 6] = [
    ("US$", "dólar", "dólares", false), ("U$", "dólar", "dólares", false), ("R$", "real", "reais", false),
    ("$", "dólar", "dólares", false), ("€", "euro", "euros", false), ("£", "libra", "libras", true),
];

fn unit(n: u64, f: bool) -> &'static str {
    match (n, f) { (1, true) => "uma", (2, true) => "duas", _ => UNITS[n as usize] }
}

fn below_1000(n: u64, f: bool) -> String {
    if n == 100 { return "cem".into(); }
    let (h, r) = ((n / 100) as usize, n % 100);
    let mut p: Vec<String> = vec![];
    if h > 0 { p.push(if f { HUNDREDS[h].replace("entos", "entas") } else { HUNDREDS[h].into() }); }
    if r > 0 && r < 20 { p.push(unit(r, f).into()); }
    if r >= 20 {
        p.push(TENS[(r / 10) as usize].into());
        if r % 10 > 0 { p.push(unit(r % 10, f).into()); }
    }
    p.join(" e ")
}

/// Um inteiro (ate 999 bilhoes) por extenso; `f` = feminino ("duas", "duzentas mil").
pub fn cardinal(n: u64, f: bool) -> String {
    if n == 0 { return "zero".into(); }
    if n >= 1_000_000_000_000 { return digits(&n.to_string()); }
    let mut parts: Vec<(String, u64)> = vec![];
    let mut r = n;
    for (g, one, many) in [(1_000_000_000, "bilhão", "bilhões"), (1_000_000, "milhão", "milhões")] {
        let q = r / g;
        if q > 0 { parts.push((format!("{} {}", below_1000(q, false), if q == 1 { one } else { many }), q * g)); }
        r %= g;
    }
    let q = r / 1000;
    if q > 0 { parts.push((if q == 1 { "mil".into() } else { format!("{} mil", below_1000(q, f)) }, q * 1000)); }
    if r % 1000 > 0 { parts.push((below_1000(r % 1000, f), r % 1000)); }
    // "dois mil e quinhentos", "mil duzentos e trinta": o "e" so antes da ultima parte pequena ou redonda
    let mut s = String::new();
    for (i, (w, v)) in parts.iter().enumerate() {
        if i > 0 {
            let lead = v / 10u64.pow(v.ilog10());
            s.push_str(if i == parts.len() - 1 && (*v < 100 || v % 10u64.pow(v.ilog10()) == 0 && lead > 0) { " e " } else { " " });
        }
        s.push_str(w);
    }
    s
}

/// Ordinal ate 999 ("vigésimo primeiro").
fn ordinal(n: u64, f: bool) -> String {
    if n == 0 || n > 999 { return cardinal(n, f); }
    let w = [ORD_H[(n / 100) as usize], ORD_T[(n / 10 % 10) as usize], ORD_U[(n % 10) as usize]];
    let s = w.iter().filter(|w| !w.is_empty()).copied().collect::<Vec<_>>().join(" ");
    if f { s.split(' ').map(|w| format!("{}a", &w[..w.len() - 1])).collect::<Vec<_>>().join(" ") } else { s }
}

/// Digito a digito.
fn digits(s: &str) -> String {
    s.chars().filter_map(|c| c.to_digit(10)).map(|d| UNITS[d as usize]).collect::<Vec<_>>().join(" ")
}

/// Se a palavra pede numero no feminino (pelo fim, com as excecoes mais comuns).
fn feminine(w: &str) -> bool {
    const MASC_A: [&str; 16] = ["dia", "problema", "sistema", "tema", "mapa", "programa", "planeta", "idioma", "clima", "cinema",
                                "esquema", "poema", "telefonema", "diploma", "drama", "pijama"];
    const FEM: [&str; 26] = ["vez", "vezes", "noite", "noites", "tarde", "tardes", "mulher", "mulheres", "cor", "cores", "flor", "flores",
                             "mãe", "mães", "parte", "partes", "chave", "chaves", "fase", "fases", "frase", "frases", "rede", "redes",
                             "lei", "leis"];
    let w = w.to_lowercase();
    let stem = w.strip_suffix('s').unwrap_or(&w);
    if MASC_A.contains(&stem) { return false; }
    if FEM.contains(&w.as_str()) { return true; }
    ["a", "as", "ção", "ções", "são", "sões", "dade", "dades", "gem", "gens", "ie", "ies", "ise", "ises"].iter().any(|s| w.ends_with(s))
}

/// Um valor com virgula decimal ("3,5", "1.234,56" sem os pontos): inteiro e a parte depois da virgula.
fn value(int: &str, frac: Option<&str>, f: bool) -> Option<String> {
    let n: u64 = int.parse().ok()?;
    let mut s = cardinal(n, f);
    if let Some(fr) = frac {
        s.push_str(" vírgula ");
        s.push_str(&if fr.starts_with('0') { digits(fr) } else { cardinal(fr.parse().ok()?, false) });
    }
    Some(s)
}

/// "1.234" ou "1.234,56" -> ("1234", Some("56")); "3,5" -> ("3", Some("5")); "42" -> ("42", None). `None` = outra coisa.
fn amount(tok: &str) -> Option<(String, Option<&str>)> {
    let (int, frac) = match tok.split_once(',') { Some((a, b)) => (a, Some(b)), None => (tok, None) };
    if frac.is_some_and(|f| f.is_empty() || !f.bytes().all(|b| b.is_ascii_digit())) { return None; }
    let g: Vec<&str> = int.split('.').collect();
    let ok = g.iter().all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        && (g.len() == 1 || (g[0].len() <= 3 && g[1..].iter().all(|p| p.len() == 3)));
    ok.then(|| (g.concat(), frac))
}

fn next_word(c: &[char], mut i: usize) -> String {
    while i < c.len() && c[i] == ' ' { i += 1; }
    c[i..].iter().take_while(|c| c.is_alphabetic()).collect()
}

/// Fim de um trecho numerico que comeca em `i`: digitos, com `.,:/-h` entre digitos.
fn chunk_end(c: &[char], i: usize) -> usize {
    let mut j = i;
    while j < c.len() {
        if c[j].is_ascii_digit() || (".,:/-h".contains(c[j]) && c.get(j + 1).is_some_and(|d| d.is_ascii_digit())) { j += 1; } else { break; }
    }
    j
}

fn starts_with(c: &[char], i: usize, s: &str) -> bool {
    let n = s.chars().count();
    i + n <= c.len() && c[i..i + n].iter().copied().eq(s.chars())
}

/// Uma unidade em `i` (depois de no maximo um espaco), inteira (sem letra colada depois).
fn measure(c: &[char], i: usize) -> Option<(usize, &'static (&'static str, &'static str, &'static str, bool))> {
    let i = if c.get(i) == Some(&' ') { i + 1 } else { i };
    MEASURES.iter().find(|m| starts_with(c, i, m.0) && !c.get(i + m.0.chars().count()).is_some_and(|x| x.is_alphanumeric()))
        .map(|m| (i + m.0.chars().count(), m))
}

/// O trecho numerico `c[i..e]` por extenso e onde o texto continua.
fn number(c: &[char], i: usize, e: usize) -> (String, usize) {
    let tok: String = c[i..e].iter().collect();
    let parts = |sep: char| tok.split(sep).map(|p| p.parse::<u64>().ok()).collect::<Option<Vec<_>>>().unwrap_or_default();
    // 14h30
    if let Some((h, m)) = tok.split_once('h').and_then(|(h, m)| Some((h.parse::<u64>().ok()?, m.parse::<u64>().ok()?))) {
        if h < 24 && m < 60 && !tok.contains(['.', ',', ':', '/', '-']) { return (hour(h, m), e); }
    }
    if tok.contains(':') {
        let p = parts(':');
        if let [h, m] = p[..] && h < 24 && m < 60 { return (hour(h, m), e); }
        return (p.iter().map(|n| cardinal(*n, false)).collect::<Vec<_>>().join(" "), e);
    }
    if tok.contains('/') {
        let p = parts('/');
        if let [d, m, ..] = p[..] && (1..=31).contains(&d) && (1..=12).contains(&m) && p.len() <= 3 {
            let mut s = format!("{} de {}", if d == 1 { "primeiro".into() } else { cardinal(d, false) }, MONTHS[m as usize - 1]);
            if let Some(y) = p.get(2) { s.push_str(&format!(" de {}", cardinal(*y, false))); }
            return (s, e);
        }
        return (p.iter().map(|n| cardinal(*n, false)).collect::<Vec<_>>().join(" barra "), e);
    }
    if tok.contains('-') {
        let g: Vec<&str> = tok.split('-').collect();
        // telefone, CEP: digito a digito; senao um intervalo ("10-20")
        if g.iter().map(|p| p.len()).sum::<usize>() >= 8 || g.iter().any(|p| p.len() >= 4) && g.len() > 2 || g.len() == 2 && g[0].len() >= 4 && g[1].len() >= 3 {
            return (g.iter().map(|p| digits(p)).collect::<Vec<_>>().join(", "), e);
        }
        return (parts('-').iter().map(|n| cardinal(*n, false)).collect::<Vec<_>>().join(" a "), e);
    }
    let Some((int, frac)) = amount(&tok) else {
        // versao, IP: "3.12" -> "três ponto doze"
        let s = tok.split(['.', ',']).map(|p| if p.len() > 1 && p.starts_with('0') { digits(p) } else { p.parse().map_or_else(|_| p.to_string(), |n| cardinal(n, false)) });
        return (s.collect::<Vec<_>>().join(if tok.contains('.') { " ponto " } else { ", " }), e);
    };
    let n: u64 = int.parse().unwrap_or(0);
    // longo demais, ou zero a esquerda em 3+ digitos: digito a digito (documento, codigo)
    if frac.is_none() && (int.len() >= 8 && !tok.contains('.') || int.len() >= 3 && int.starts_with('0')) { return (digits(&int), e); }
    let one = n == 1 && frac.is_none();
    // ordinal
    if frac.is_none() && let Some(&o) = c.get(e) && (o == 'º' || o == 'ª') { return (ordinal(n, o == 'ª'), e + 1); }
    if c.get(e) == Some(&'%') { return (format!("{} por cento", value(&int, frac, false).unwrap_or_default()), e + 1); }
    // 3 x 4, 1920x1080
    if c.get(e) == Some(&'x') && c.get(e + 1).is_some_and(|d| d.is_ascii_digit()) {
        let (b, end) = number(c, e + 1, chunk_end(c, e + 1));
        return (format!("{} por {b}", value(&int, frac, false).unwrap_or_default()), end);
    }
    // "2x mais rapido": vezes
    if c.get(e) == Some(&'x') && !c.get(e + 1).is_some_and(|d| d.is_alphanumeric()) {
        return (format!("{} {}", value(&int, frac, true).unwrap_or_default(), if one { "vez" } else { "vezes" }), e + 1);
    }
    if let Some((end, (_, sing, plur, f))) = measure(c, e) {
        return (format!("{} {}", value(&int, frac, *f).unwrap_or_default(), if one { sing } else { plur }), end);
    }
    (value(&int, frac, feminine(&next_word(c, e))).unwrap_or(tok.clone()), e)
}

fn hour(h: u64, m: u64) -> String {
    let mut s = format!("{} {}", cardinal(h, true), if h == 1 { "hora" } else { "horas" });
    if m > 0 { s.push_str(&format!(" e {}", cardinal(m, false))); }
    s
}

/// `R$ 10,50` em `i` (ja no simbolo): o valor por extenso e onde o texto continua.
fn money(c: &[char], i: usize) -> Option<(String, usize)> {
    let (sym, sing, plur, f) = MONEY.iter().find(|m| starts_with(c, i, m.0))?;
    let mut j = i + sym.chars().count();
    if c.get(j) == Some(&' ') { j += 1; }
    if !c.get(j).is_some_and(|d| d.is_ascii_digit()) { return None; }
    let e = chunk_end(c, j);
    let tok: String = c[j..e].iter().collect();
    let (int, frac) = amount(&tok)?;
    let n: u64 = int.parse().ok()?;
    // R$ 2 milhoes, R$ 1,5 bilhao
    let w = next_word(c, e);
    if ["mil", "milhão", "milhões", "bilhão", "bilhões"].contains(&w.as_str()) {
        let end = e + c[e..].iter().take_while(|c| **c == ' ').count() + w.chars().count();
        return Some((format!("{} {w} de {plur}", value(&int, frac, *f && w == "mil")?), end));
    }
    let cents: u64 = match frac { Some(f) if f.len() == 1 => f.parse::<u64>().ok()? * 10, Some(f) if f.len() == 2 => f.parse().ok()?, None => 0, _ => return None };
    let mut s = String::new();
    if n > 0 || cents == 0 {
        s = format!("{}{} {}", cardinal(n, *f), if n >= 1_000_000 && n % 1_000_000 == 0 { " de" } else { "" }, if n == 1 { sing } else { plur });
    }
    if cents > 0 {
        if n > 0 { s.push_str(" e "); }
        s.push_str(&format!("{} {}", cardinal(cents, false), if cents == 1 { "centavo" } else { "centavos" }));
    }
    Some((s, e))
}

/// O texto com numeros, simbolos e abreviacoes por extenso.
pub fn pt(text: &str) -> String {
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 32);
    let mut i = 0;
    let near_digit = |i: usize| {
        let before = c[..i].iter().rev().find(|c| **c != ' ').is_some_and(|c| c.is_ascii_digit() || *c == '%');
        let after = c[i + 1..].iter().find(|c| **c != ' ').is_some_and(|c| c.is_ascii_digit());
        before || after
    };
    while i < c.len() {
        let prev = if i > 0 { c[i - 1] } else { ' ' };
        if !prev.is_alphanumeric() && let Some((s, e)) = money(c.as_slice(), i) {
            out.push_str(&s);
            i = e;
            continue;
        }
        if c[i].is_ascii_digit() && !prev.is_alphabetic() {
            let (s, e) = number(&c, i, chunk_end(&c, i));
            out.push_str(&s);
            i = e;
            // "3 x 4": vezes
            if starts_with(&c, i, " x ") && c.get(i + 3).is_some_and(|d| d.is_ascii_digit()) { out.push_str(" vezes "); i += 3; }
            continue;
        }
        if c[i].is_alphabetic() && !prev.is_alphanumeric() {
            if let Some((a, w)) = ABBREV.iter().find(|a| starts_with(&c, i, a.0)) {
                let e = i + a.chars().count();
                out.push_str(w);
                // `etc.` no fim da frase: o ponto fica
                let rest = c[e..].iter().find(|c| **c != ' ');
                if *a == "etc." && rest.is_none_or(|c| c.is_uppercase() || *c == '\n') { out.push('.'); }
                i = e;
                continue;
            }
            let e = i + c[i..].iter().take_while(|c| c.is_alphanumeric()).count();
            out.extend(&c[i..e]);
            i = e;
            continue;
        }
        match c[i] {
            '-' if c.get(i + 1).is_some_and(|d| d.is_ascii_digit()) && !prev.is_alphanumeric() => out.push_str("menos "),
            '+' if near_digit(i) => out.push_str(" mais "),
            '=' if near_digit(i) => out.push_str(" igual a "),
            '×' if near_digit(i) => out.push_str(" vezes "),
            '&' => out.push_str(" e "),
            x => out.push(x),
        }
        i += 1;
    }
    // espacos dobrados pelos simbolos
    let mut s = String::with_capacity(out.len());
    for ch in out.chars() { if !(ch == ' ' && s.ends_with(' ')) { s.push(ch); } }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cardinals() {
        let c = |n| cardinal(n, false);
        assert_eq!(c(0), "zero");
        assert_eq!(c(21), "vinte e um");
        assert_eq!(c(100), "cem");
        assert_eq!(c(101), "cento e um");
        assert_eq!(c(234), "duzentos e trinta e quatro");
        assert_eq!(c(1000), "mil");
        assert_eq!(c(1234), "mil duzentos e trinta e quatro");
        assert_eq!(c(1200), "mil e duzentos");
        assert_eq!(c(1050), "mil e cinquenta");
        assert_eq!(c(2500), "dois mil e quinhentos");
        assert_eq!(c(1999), "mil novecentos e noventa e nove");
        assert_eq!(c(2024), "dois mil e vinte e quatro");
        assert_eq!(c(1_000_000), "um milhão");
        assert_eq!(c(1_500_000), "um milhão e quinhentos mil");
        assert_eq!(c(2_340_000), "dois milhões trezentos e quarenta mil");
        assert_eq!(c(3_000_000_001), "três bilhões e um");
        assert_eq!(cardinal(2, true), "duas");
        assert_eq!(cardinal(221_200, true), "duzentas e vinte e uma mil e duzentas");
        assert_eq!(ordinal(21, false), "vigésimo primeiro");
        assert_eq!(ordinal(2, true), "segunda");
    }

    #[test]
    fn text() {
        let cases = [
            ("São 1.234 pessoas e 3,5 quilos.", "São mil duzentas e trinta e quatro pessoas e três vírgula cinco quilos."),
            ("O preço é R$ 10,50 ou US$ 7.", "O preço é dez reais e cinquenta centavos ou sete dólares."),
            ("Custa R$ 1,00, R$ 0,05 ou R$ 2 milhões.", "Custa um real, cinco centavos ou dois milhões de reais."),
            ("A taxa subiu 25% em 2024.", "A taxa subiu vinte e cinco por cento em dois mil e vinte e quatro."),
            ("Chego às 14h30, no dia 05/03.", "Chego às catorze horas e trinta, no dia cinco de março."),
            ("Às 1h ou 21:05 de 1/1/2025.", "Às uma hora ou vinte e uma horas e cinco de primeiro de janeiro de dois mil e vinte e cinco."),
            ("Ele ficou em 1º lugar, ela em 2ª.", "Ele ficou em primeiro lugar, ela em segunda."),
            ("Velocidade de 120 km/h e 1 kg.", "Velocidade de cento e vinte quilômetros por hora e um quilo."),
            ("Temos 2 opções: ex. café, chá etc.", "Temos duas opções: por exemplo café, chá etcétera."),
            ("O Sr. Silva e a Dra. Ana, vs. o time.", "O senhor Silva e a doutora Ana, versus o time."),
            ("A versão 3.12 saiu em 1999.", "A versão três ponto doze saiu em mil novecentos e noventa e nove."),
            ("Ligue 11 98765-4321.", "Ligue onze nove oito sete seis cinco, quatro três dois um."),
            ("De 10-20 dias, 2 dias, 2 semanas, 200 vezes.", "De dez a vinte dias, dois dias, duas semanas, duzentas vezes."),
            ("Faz -5 °C e 2 + 2 = 4.", "Faz menos cinco graus Celsius e dois mais dois igual a quatro."),
            ("Tela 1920x1080, foto 3 x 4.", "Tela mil novecentos e vinte por mil e oitenta, foto três vezes quatro."),
            ("Código 007 e CPF 12345678901.", "Código zero zero sete e CPF um dois três quatro cinco seis sete oito nove zero um."),
            ("Fim etc. Depois", "Fim etcétera. Depois"),
            ("É 2x mais rápido, 1,5x o custo; às 8h, 10 mil anos e 3 GB.", "É duas vezes mais rápido, uma vírgula cinco vezes o custo; às oito horas, dez mil anos e três gigabytes."),
            ("Texto sem números, A4 e mp3.", "Texto sem números, A4 e mp3."),
        ];
        let bad: Vec<String> = cases.iter().filter(|(a, b)| pt(a) != *b).map(|(a, b)| format!("{a}\n  deu    {}\n  queria {b}", pt(a))).collect();
        assert!(bad.is_empty(), "\n{}", bad.join("\n"));
    }
}
