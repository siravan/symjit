use anyhow::{anyhow, Result};

use super::instruction::{
    ComplexRational, ConstType, Instruction, Rational, Slot, SymbolicaModel, Value,
};

#[derive(Debug, Clone, PartialEq)]
enum Token {
    LeftParen,
    RightParen,
    LeftBracket,
    RightBracket,
    Comma,
    Number(i128, i128),
    Imaginary(i128, i128),
    // a number that is not an exact i128 fraction: decimal or exponent notation (`1e-28`, as
    // Composer writes constants outside the i128 range), or a fraction whose parts overflow i128
    Real(f64),
    ImaginaryReal(f64),
    Ident(String),
    True,
    False,
}

#[derive(Debug)]
struct Tokenizer {
    buf: String,
    pos: usize,
}

impl Tokenizer {
    fn new(s: String) -> Tokenizer {
        Tokenizer { buf: s, pos: 0 }
    }

    /// the character at the position, or '\0' at the end of the text
    fn char(&self) -> char {
        self.buf[self.pos..].chars().next().unwrap_or('\0')
    }

    /// the first character that is not white space, or '\0' at the end of the text (truncated
    /// text is an error of the parser, not a panic)
    fn head(&mut self) -> char {
        while !self.eof() && self.char().is_whitespace() {
            self.advance();
        }

        self.char()
    }

    fn advance(&mut self) {
        if !self.eof() {
            self.pos += self.char().len_utf8();
        }
    }

    fn eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    /// the digits at the head (none: an empty string)
    fn digits(&mut self) -> String {
        let mut s = String::new();
        while !self.eof() && self.char().is_ascii_digit() {
            s.push(self.char());
            self.advance();
        }
        s
    }

    fn parse_num(&mut self) -> Option<Token> {
        let sign = if self.head() == '-' {
            self.advance();
            -1
        } else if self.head() == '+' {
            self.advance();
            1
        } else {
            1
        };

        let mut num = self.digits();

        // decimal or exponent notation (no whitespace inside a number)
        let mut decimal = false;
        if !self.eof() && self.char() == '.' {
            decimal = true;
            self.advance();
            num.push('.');
            num.push_str(&self.digits());
        }
        if !self.eof() && (self.char() == 'e' || self.char() == 'E') {
            decimal = true;
            self.advance();
            num.push('e');
            if !self.eof() && (self.char() == '-' || self.char() == '+') {
                num.push(self.char());
                self.advance();
            }
            num.push_str(&self.digits());
        }

        let is_imaginary = if self.head() == '𝑖' {
            self.advance();
            true
        } else {
            false
        };

        let den = if self.head() == '/' {
            self.advance();
            self.digits()
        } else {
            String::from("1")
        };

        let num = if num.is_empty() { String::from("0") } else { num };
        let den = if den.is_empty() { String::from("0") } else { den };

        if !decimal
            && let (Ok(n), Ok(d)) = (num.parse::<i128>(), den.parse::<i128>()) {
                return if is_imaginary {
                    Some(Token::Imaginary(sign * n, d))
                } else {
                    Some(Token::Number(sign * n, d))
                };
            }

        // correctly rounded parts: exact for the fractions of f64 values (a numerator below 2^53, a
        // power-of-two denominator up to 2^1023)
        let x = sign as f64 * num.parse::<f64>().ok()? / den.parse::<f64>().ok()?;

        if is_imaginary {
            Some(Token::ImaginaryReal(x))
        } else {
            Some(Token::Real(x))
        }
    }
}

impl Iterator for Tokenizer {
    type Item = Token;

    fn next(&mut self) -> Option<Self::Item> {
        // white space up to the end of the text
        if self.head() == '\0' && self.eof() {
            return None;
        }

        {
            match self.head() {
                ',' => {
                    self.advance();
                    Some(Token::Comma)
                }
                '(' => {
                    self.advance();
                    Some(Token::LeftParen)
                }
                ')' => {
                    self.advance();
                    Some(Token::RightParen)
                }
                '[' => {
                    self.advance();
                    Some(Token::LeftBracket)
                }
                ']' => {
                    self.advance();
                    Some(Token::RightBracket)
                }
                '0'..='9' | '-' | '+' => self.parse_num(),
                '\'' => {
                    let mut s = String::new();
                    self.advance();
                    while self.head() != '\'' {
                        if self.eof() {
                            // an unterminated quoted name
                            return None;
                        }
                        s.push(self.head());
                        self.advance();
                    }
                    self.advance();
                    Some(Token::Ident(s))
                }
                c if c.is_ascii() => {
                    let mut s = String::from(c);
                    self.advance();
                    // a name may hold underscores (`my_fun`, `symbolica_sin`) and, from Symbolica 3,
                    // its namespace (`symbolica::csch`)
                    while self.head().is_ascii_alphanumeric() || matches!(self.head(), '_' | ':') {
                        s.push(self.head());
                        self.advance();
                    }

                    match s.as_str() {
                        "True" => Some(Token::True),
                        "False" => Some(Token::False),
                        _ => Some(Token::Ident(s)),
                    }
                }
                _ => None,
            }
        }
    }
}

pub struct Parser {
    lex: Tokenizer,
}

impl Parser {
    pub fn new(s: String) -> Parser {
        Parser {
            lex: Tokenizer::new(s),
        }
    }

    fn pos(&self) -> usize {
        self.lex.pos
    }

    fn expects(&mut self, pat: Token) -> Result<()> {
        if let Some(t) = self.lex.next()
            && t == pat {
                return Ok(());
            }
        Err(anyhow!("cannot find {:?} at {:?}", pat, self.pos()))
    }

    fn parse_num(&mut self) -> Result<i128> {
        if let Some(Token::Number(num, 1)) = self.next() {
            Ok(num)
        } else {
            Err(anyhow!("expects a number"))
        }
    }

    fn parse_ident(&mut self) -> Result<String> {
        if let Some(Token::Ident(name)) = self.next() {
            Ok(name)
        } else {
            Err(anyhow!("expects an identifier"))
        }
    }

    fn parse_bool(&mut self) -> Result<bool> {
        match self.next() {
            Some(Token::True) => Ok(true),
            Some(Token::False) => Ok(false),
            _ => Err(anyhow!("expects a boolean value")),
        }
    }

    fn next(&mut self) -> Option<Token> {
        self.lex.next()
    }

    pub fn parse(&mut self) -> Result<SymbolicaModel> {
        self.expects(Token::LeftParen)?;
        let instructions = self.parse_instructions()?;
        self.expects(Token::Comma)?;
        let n = self.parse_num()?;
        self.expects(Token::Comma)?;
        let constants = self.parse_constants()?;
        self.expects(Token::RightParen)?;
        Ok(SymbolicaModel(instructions, n as usize, constants))
    }

    fn parse_instructions(&mut self) -> Result<Vec<Instruction>> {
        self.expects(Token::LeftBracket)?;
        let mut v: Vec<Instruction> = Vec::new();

        loop {
            v.push(self.parse_instruction()?);

            match self.next() {
                Some(Token::Comma) => {}
                Some(Token::RightBracket) => break,
                _ => return Err(anyhow!("expects , or ]")),
            }
        }

        Ok(v)
    }

    fn parse_instruction(&mut self) -> Result<Instruction> {
        self.expects(Token::LeftParen)?;

        let inst = match self.parse_ident()?.as_str() {
            "add" => self.parse_add(),
            "mul" => self.parse_mul(),
            "div" => self.parse_div(),
            "pow" => self.parse_pow(),
            "powf" => self.parse_powf(),
            "fun" => self.parse_fun(),
            "external_fun" => self.parse_external_fun(),
            "assign" => self.parse_assign(),
            "if_else" => self.parse_ifelse(),
            "goto" => self.parse_goto(),
            "label" => self.parse_label(),
            "join" => self.parse_join(),
            _ => return Err(anyhow!("unrecognized instruction")),
        };

        self.expects(Token::RightParen)?;
        inst
    }

    fn parse_slot(&mut self) -> Result<Slot> {
        self.expects(Token::LeftParen)?;
        let ident = self.parse_ident()?;
        self.expects(Token::Comma)?;
        let idx = self.parse_num()? as usize;
        self.expects(Token::RightParen)?;

        let slot = match ident.as_str() {
            "param" => Slot::Param(idx),
            "out" => Slot::Out(idx),
            "temp" => Slot::Temp(idx),
            "const" => Slot::Const(idx),
            _ => return Err(anyhow!("unrecognized slot name")),
        };

        Ok(slot)
    }

    fn parse_slots(&mut self) -> Result<Vec<Slot>> {
        self.expects(Token::LeftBracket)?;

        let mut slots: Vec<Slot> = Vec::new();

        loop {
            slots.push(self.parse_slot()?);

            match self.next() {
                Some(Token::Comma) => {}
                Some(Token::RightBracket) => break,
                _ => return Err(anyhow!("expects , or ]")),
            }
        }

        Ok(slots)
    }

    fn parse_tags(&mut self) -> Result<Vec<String>> {
        self.expects(Token::LeftBracket)?;

        let mut tags: Vec<String> = Vec::new();

        loop {
            if self.lex.head() == ']' {
                self.lex.advance();
                break;
            }

            tags.push(self.parse_ident()?);

            match self.next() {
                Some(Token::Comma) => {}
                Some(Token::RightBracket) => break,
                _ => return Err(anyhow!("expects , or ]")),
            }
        }

        Ok(tags)
    }

    fn parse_add(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let dst = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let args = self.parse_slots()?;
        self.expects(Token::Comma)?;
        let n = self.parse_num()? as usize;
        Ok(Instruction::Add(dst, args, n))
    }

    fn parse_mul(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let dst = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let args = self.parse_slots()?;
        self.expects(Token::Comma)?;
        let n = self.parse_num()? as usize;
        Ok(Instruction::Mul(dst, args, n))
    }

    fn parse_div(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let dst = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let numerator = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let denominator = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let numerator_is_real = self.parse_bool()?;
        self.expects(Token::Comma)?;
        let denominator_is_real = self.parse_bool()?;
        Ok(Instruction::Div(
            dst,
            numerator,
            denominator,
            numerator_is_real,
            denominator_is_real,
        ))
    }

    fn parse_pow(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let dst = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let arg = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let n = self.parse_num()?;
        self.expects(Token::Comma)?;
        let b = self.parse_bool()?;
        Ok(Instruction::Pow(dst, arg, n as i64, b))
    }

    fn parse_powf(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let dst = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let arg = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let n = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let b = self.parse_bool()?;
        Ok(Instruction::Powf(dst, arg, n, b))
    }

    fn parse_fun(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let dst = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let mut name = self.parse_ident()?;
        self.expects(Token::Comma)?;

        let args;

        let b = if self.lex.head() == '[' {
            // v2
            let _tags = self.parse_tags()?;
            self.expects(Token::Comma)?;
            args = self.parse_slots()?;
            self.expects(Token::Comma)?;
            self.parse_bool()?
        } else {
            // v1
            args = vec![self.parse_slot()?];
            self.expects(Token::Comma)?;
            self.parse_bool()?
        };

        if name.contains("::") {
            // the name that Symbolica's Rust interface gives it: `symbolica_csch`, `python_f` (which
            // is not a built-in function, whatever `f` is)
            name = name.replace("::", "_");
        } else if !name.starts_with("composer_") {
            name = format!("symbolica_{}", name);
        }

        Ok(Instruction::Fun(dst, name, args, b))
    }

    fn parse_external_fun(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let dst = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let name = self.parse_ident()?;
        self.expects(Token::Comma)?;
        let args = self.parse_slots()?;

        Ok(Instruction::ExternalFun(dst, name, args))
    }

    fn parse_assign(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let dst = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let arg = self.parse_slot()?;

        Ok(Instruction::Assign(dst, arg))
    }

    fn parse_ifelse(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let cond = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let label = self.parse_num()?;

        Ok(Instruction::IfElse(cond, label as usize))
    }

    fn parse_goto(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let label = self.parse_num()?;

        Ok(Instruction::Goto(label as usize))
    }

    fn parse_label(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let label = self.parse_num()?;

        Ok(Instruction::Label(label as usize))
    }

    fn parse_join(&mut self) -> Result<Instruction> {
        self.expects(Token::Comma)?;
        let dst = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let cond = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let t = self.parse_slot()?;
        self.expects(Token::Comma)?;
        let f = self.parse_slot()?;

        Ok(Instruction::Join(dst, cond, t, f))
    }

    fn parse_constants(&mut self) -> Result<Vec<ConstType>> {
        self.expects(Token::LeftBracket)?;

        let mut v: Vec<ConstType> = Vec::new();

        loop {
            // an empty list, or a comma before the bracket
            if self.lex.head() == ']' {
                self.next();
                break;
            }

            // a constant that is not a number (e.g. quoted: '1') is an error: skipping it would
            // shift the constants after it
            v.push(
                self.parse_const()
                    .map_err(|e| anyhow!("constant {}: {} at {}", v.len(), e, self.pos()))?,
            );

            match self.next() {
                Some(Token::Comma) => {}
                Some(Token::RightBracket) => break,
                _ => return Err(anyhow!("expects , or ]")),
            }
        }

        Ok(v)
    }

    fn parse_const(&mut self) -> Result<ConstType> {
        // number is a/b + c/d*𝑖
        let mut a = 0.0;
        let mut b = 1.0;
        let mut c = 0.0;
        let mut d = 1.0;

        let imaginary = |t: Option<Token>| match t {
            Some(Token::Imaginary(x, y)) => Some((x as f64, y as f64)),
            Some(Token::ImaginaryReal(x)) => Some((x, 1.0)),
            _ => None,
        };

        match self.lex.next() {
            Some(Token::Imaginary(x, y)) => {
                c = x as f64;
                d = y as f64;
            }
            Some(Token::ImaginaryReal(x)) => {
                c = x;
            }
            Some(Token::Number(x, y)) => {
                a = x as f64;
                b = y as f64;

                if (self.lex.head() == '-' || self.lex.head() == '+')
                    && let Some((x, y)) = imaginary(self.lex.next()) {
                        c = x;
                        d = y;
                    }
            }
            Some(Token::Real(x)) => {
                a = x;

                if (self.lex.head() == '-' || self.lex.head() == '+')
                    && let Some((x, y)) = imaginary(self.lex.next()) {
                        c = x;
                        d = y;
                    }
            }
            Some(Token::Ident(s)) if s == "nan" || s == "NaN" => {
                a = f64::NAN;
            }
            _ => return Err(anyhow!("expects a number")),
        }

        if c == 0.0 {
            Ok(ConstType::Single(a / b))
        } else {
            Ok(ConstType::Complex(ComplexRational {
                re: Rational {
                    numerator: Value::Single(a),
                    denominator: Value::Single(b),
                },
                im: Rational {
                    numerator: Value::Single(c),
                    denominator: Value::Single(d),
                },
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the constants of a one-instruction program, as `get_instructions` writes them
    fn constants(text: &str) -> Vec<f64> {
        let model = Parser::new(format!("([('assign', ('out', 0), ('const', 0))], 0, [{}])", text))
            .parse()
            .unwrap();
        model
            .2
            .iter()
            .map(|c| match c {
                ConstType::Single(x) => *x,
                _ => panic!("expects a real constant"),
            })
            .collect()
    }

    #[test]
    fn small_fractions_stay_exact() {
        assert_eq!(constants("1/3, -7, 0, 5/2"), vec![1.0 / 3.0, -7.0, 0.0, 2.5]);
    }

    #[test]
    fn fractions_beyond_i128() {
        // Python's exact fractions of 1e-28 (denominator 2^145) and 3e38 (numerator > 2^127) used to
        // wrap around in i128 (1e-28 was read as inf)
        assert_eq!(
            constants(
                "8920298079412249/89202980794122492566142873090593446023921664, \
                 300000000000000012135895401846682943488, -300000000000000012135895401846682943488"
            ),
            vec![1e-28, 3e38, -3e38]
        );
    }

    #[test]
    fn decimal_and_exponent_notation() {
        assert_eq!(
            constants("1e-28, 3e+38, -2.5e-200, 1.5, 5e-324, 1e999, -1e999"),
            vec![1e-28, 3e38, -2.5e-200, 1.5, 5e-324, f64::INFINITY, f64::NEG_INFINITY]
        );
        let v = constants("nan");
        assert!(v.len() == 1 && v[0].is_nan());
    }
}
