//! The board: FEN in and out, moves made and taken back, and its Zobrist hash.

use std::fmt;

use crate::bitboard::{
    BETWEEN, Bitboard, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKS, Square, bishop_attacks,
    rook_attacks,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    White,
    Black,
}

impl std::ops::Not for Color {
    type Output = Color;
    fn not(self) -> Color {
        if self == Color::White { Color::Black } else { Color::White }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Piece {
    Pawn,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
}

impl Piece {
    pub const ALL: [Piece; 6] =
        [Piece::Pawn, Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen, Piece::King];
    pub const PROMOTIONS: [Piece; 4] = [Piece::Queen, Piece::Knight, Piece::Rook, Piece::Bishop];

    fn letter(self) -> char {
        ['p', 'n', 'b', 'r', 'q', 'k'][self as usize]
    }
}

/// From-square in bits 0-5, to-square in 6-11, then what is special about it.
/// Castling is the king's move, as in UCI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Move(u16);

const EN_PASSANT: u16 = 1 << 12;
const CASTLING: u16 = 2 << 12;
const PROMOTION: u16 = 4 << 12; // plus the piece, Knight = 0 to Queen = 3

impl Move {
    pub fn normal(from: Square, to: Square) -> Move {
        Move(from as u16 | (to as u16) << 6)
    }
    pub fn en_passant(from: Square, to: Square) -> Move {
        Move(Move::normal(from, to).0 | EN_PASSANT)
    }
    pub fn castling(from: Square, to: Square) -> Move {
        Move(Move::normal(from, to).0 | CASTLING)
    }
    pub fn promotion(from: Square, to: Square, piece: Piece) -> Move {
        Move(Move::normal(from, to).0 | PROMOTION | (piece as u16 - 1) << 12)
    }
    pub fn from(self) -> Square {
        (self.0 & 63) as Square
    }
    pub fn to(self) -> Square {
        (self.0 >> 6 & 63) as Square
    }
    pub fn is_en_passant(self) -> bool {
        self.0 >> 12 == EN_PASSANT >> 12
    }
    pub fn is_castling(self) -> bool {
        self.0 >> 12 == CASTLING >> 12
    }
    pub fn promoted_to(self) -> Option<Piece> {
        (self.0 & PROMOTION != 0).then(|| Piece::ALL[(self.0 >> 12 & 3) as usize + 1])
    }
}

fn square_name(square: Square) -> String {
    format!("{}{}", (b'a' + (square % 8) as u8) as char, square / 8 + 1)
}

/// UCI notation.
impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}{}", square_name(self.from()), square_name(self.to()))?;
        self.promoted_to().map_or(Ok(()), |piece| write!(f, "{}", piece.letter()))
    }
}

/// One right to castle: the king's path, the rook's, and what must be empty.
pub struct Castle {
    pub right: u8,
    letter: char,
    pub king: (Square, Square),
    pub rook: (Square, Square),
}

/// Two per colour, White's first, kingside first.
pub static CASTLES: [Castle; 4] = [
    Castle { right: 1, letter: 'K', king: (4, 6), rook: (7, 5) },
    Castle { right: 2, letter: 'Q', king: (4, 2), rook: (0, 3) },
    Castle { right: 4, letter: 'k', king: (60, 62), rook: (63, 61) },
    Castle { right: 8, letter: 'q', king: (60, 58), rook: (56, 59) },
];

/// Rights that survive a move from or to each square.
const RIGHTS_KEPT: [u8; 64] = {
    let mut kept = [15; 64];
    kept[4] = 15 & !3;
    kept[7] = 15 & !1;
    kept[0] = 15 & !2;
    kept[60] = 15 & !12;
    kept[63] = 15 & !4;
    kept[56] = 15 & !8;
    kept
};

struct Keys {
    pieces: [[[u64; 64]; 6]; 2],
    castling: [u64; 16],
    en_passant_file: [u64; 8],
    black_to_move: u64,
}

static KEYS: Keys = {
    /// splitmix64 (Steele, Lea and Flood, 2014).
    const fn random(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    let mut state = 64;
    let mut keys = Keys {
        pieces: [[[0; 64]; 6]; 2],
        castling: [0; 16],
        en_passant_file: [0; 8],
        black_to_move: random(&mut state),
    };
    let mut index = 0;
    while index < 2 * 6 * 64 {
        keys.pieces[index / 384][index / 64 % 6][index % 64] = random(&mut state);
        index += 1;
    }
    index = 0;
    while index < 16 {
        keys.castling[index] = random(&mut state);
        index += 1;
    }
    index = 0;
    while index < 8 {
        keys.en_passant_file[index] = random(&mut state);
        index += 1;
    }
    keys
};

/// What a move destroys, and `unmake` needs back.
#[derive(Clone, Copy)]
pub struct Undo {
    captured: Option<Piece>,
    castling: u8,
    en_passant: Option<Square>,
    halfmove_clock: u32,
    hash: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Position {
    by_piece: [Bitboard; 6],
    by_color: [Bitboard; 2],
    /// The same pieces by square. Colour comes from `by_color`.
    board: [Option<Piece>; 64],
    side: Color,
    castling: u8,
    /// Set only when a pawn stands ready to capture there, so that positions
    /// that play the same also hash the same.
    en_passant: Option<Square>,
    halfmove_clock: u32,
    fullmove: u32,
    hash: u64,
}

impl Position {
    pub const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    /// Reads a FEN. The two move counters may be missing.
    ///
    /// Rejects boards no game can reach where the engine relies on it: king
    /// counts, pawns on the end ranks, more pieces than promotion allows, and a
    /// king left in check. Castling and en passant claims the board does not
    /// support are dropped, as python-chess does.
    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if !(4..=6).contains(&fields.len()) {
            return Err(format!("expected 4 to 6 fields, got {}", fields.len()));
        }
        let mut position = Position {
            by_piece: [0; 6],
            by_color: [0; 2],
            board: [None; 64],
            side: match fields[1] {
                "w" => Color::White,
                "b" => Color::Black,
                other => return Err(format!("bad side to move {other:?}")),
            },
            castling: 0,
            en_passant: None,
            halfmove_clock: 0,
            fullmove: 1,
            hash: 0,
        };
        position.read_board(fields[0])?;
        position.check_board()?;

        for letter in fields[2].chars().filter(|&letter| letter != '-') {
            let index = CASTLES
                .iter()
                .position(|castle| castle.letter == letter)
                .ok_or_else(|| format!("bad castling right {letter:?}"))?;
            let castle = &CASTLES[index];
            let own = position.by_color[index / 2];
            if own & position.pieces(Piece::King) & 1 << castle.king.0 != 0
                && own & position.pieces(Piece::Rook) & 1 << castle.rook.0 != 0
            {
                position.castling |= castle.right;
            }
        }
        if fields[3] != "-" {
            let square = parse_square(fields[3])?;
            if position.passed_over_by_a_pawn(square) {
                position.set_en_passant(square);
            }
        }
        if let Some(clock) = fields.get(4) {
            position.halfmove_clock =
                clock.parse::<u16>().map_err(|_| format!("bad halfmove clock {clock:?}"))?.into();
        }
        if let Some(number) = fields.get(5) {
            position.fullmove =
                number.parse::<u16>().map_err(|_| format!("bad move number {number:?}"))?.into();
        }
        position.hash = position.full_hash();
        Ok(position)
    }

    fn read_board(&mut self, field: &str) -> Result<(), String> {
        let ranks: Vec<&str> = field.split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("expected 8 ranks, got {}", ranks.len()));
        }
        for (down, rank) in ranks.into_iter().enumerate() {
            let mut file = 0;
            for letter in rank.chars() {
                if let Some(empty) = letter.to_digit(10) {
                    file += empty as usize;
                    continue;
                }
                let piece = Piece::ALL
                    .into_iter()
                    .find(|piece| piece.letter() == letter.to_ascii_lowercase())
                    .ok_or_else(|| format!("bad piece {letter:?}"))?;
                if file >= 8 {
                    return Err(format!("rank {rank:?} is too long"));
                }
                let color = if letter.is_ascii_uppercase() { Color::White } else { Color::Black };
                self.toggle(color, piece, (7 - down) * 8 + file);
                self.board[(7 - down) * 8 + file] = Some(piece);
                file += 1;
            }
            if file != 8 {
                return Err(format!("rank {rank:?} does not have 8 squares"));
            }
        }
        Ok(())
    }

    fn check_board(&self) -> Result<(), String> {
        for color in [Color::White, Color::Black] {
            let count = |piece| (self.of(color, piece)).count_ones();
            if count(Piece::King) != 1 {
                return Err(format!("{color:?} has {} kings", count(Piece::King)));
            }
            let promoted: u32 =
                [(Piece::Knight, 2), (Piece::Bishop, 2), (Piece::Rook, 2), (Piece::Queen, 1)]
                    .into_iter()
                    .map(|(piece, at_start)| count(piece).saturating_sub(at_start))
                    .sum();
            if count(Piece::Pawn) + promoted > 8 {
                return Err(format!("{color:?} has too many pieces"));
            }
        }
        if self.pieces(Piece::Pawn) & 0xFF00_0000_0000_00FF != 0 {
            return Err("a pawn is on the first or last rank".into());
        }
        if self.attackers(self.king(!self.side), self.occupied()) & self.color(self.side) != 0 {
            return Err("the side that just moved is in check".into());
        }
        Ok(())
    }

    /// Whether the last move could have been a pawn's double step over `square`.
    fn passed_over_by_a_pawn(&self, square: Square) -> bool {
        let (rank, from, to) = match self.side {
            Color::White => (5, square + 8, square.wrapping_sub(8)),
            Color::Black => (2, square.wrapping_sub(8), square + 8),
        };
        square / 8 == rank
            && self.occupied() & (1 << square | 1 << from) == 0
            && self.of(!self.side, Piece::Pawn) & 1 << to != 0
    }

    pub fn to_fen(&self) -> String {
        let mut fen = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for square in rank * 8..rank * 8 + 8 {
                let Some(piece) = self.board[square] else {
                    empty += 1;
                    continue;
                };
                if empty > 0 {
                    fen += &empty.to_string();
                    empty = 0;
                }
                let white = self.color(Color::White) & 1 << square != 0;
                let letter = piece.letter();
                fen.push(if white { letter.to_ascii_uppercase() } else { letter });
            }
            if empty > 0 {
                fen += &empty.to_string();
            }
            if rank > 0 {
                fen.push('/');
            }
        }
        let mut rights: String = CASTLES
            .iter()
            .filter(|castle| self.castling & castle.right != 0)
            .map(|castle| castle.letter)
            .collect();
        if rights.is_empty() {
            rights.push('-');
        }
        format!(
            "{fen} {} {rights} {} {} {}",
            if self.side == Color::White { 'w' } else { 'b' },
            self.en_passant.map_or("-".into(), square_name),
            self.halfmove_clock,
            self.fullmove,
        )
    }

    pub fn side(&self) -> Color {
        self.side
    }
    pub fn hash(&self) -> u64 {
        self.hash
    }
    pub fn en_passant(&self) -> Option<Square> {
        self.en_passant
    }
    pub fn halfmove_clock(&self) -> u32 {
        self.halfmove_clock
    }
    pub fn piece_at(&self, square: Square) -> Option<Piece> {
        self.board[square]
    }
    pub fn color(&self, color: Color) -> Bitboard {
        self.by_color[color as usize]
    }
    pub fn pieces(&self, piece: Piece) -> Bitboard {
        self.by_piece[piece as usize]
    }
    pub fn of(&self, color: Color, piece: Piece) -> Bitboard {
        self.color(color) & self.pieces(piece)
    }
    pub fn occupied(&self) -> Bitboard {
        self.by_color[0] | self.by_color[1]
    }
    pub fn king(&self, color: Color) -> Square {
        self.of(color, Piece::King).trailing_zeros() as Square
    }
    pub fn in_check(&self) -> bool {
        self.attackers(self.king(self.side), self.occupied()) & self.color(!self.side) != 0
    }

    /// Pieces of both colours attacking `square`, if `occupied` were the board.
    pub fn attackers(&self, square: Square, occupied: Bitboard) -> Bitboard {
        let queens = self.pieces(Piece::Queen);
        PAWN_ATTACKS[Color::Black as usize][square] & self.of(Color::White, Piece::Pawn)
            | PAWN_ATTACKS[Color::White as usize][square] & self.of(Color::Black, Piece::Pawn)
            | KNIGHT_ATTACKS[square] & self.pieces(Piece::Knight)
            | KING_ATTACKS[square] & self.pieces(Piece::King)
            | rook_attacks(square, occupied) & (self.pieces(Piece::Rook) | queens)
            | bishop_attacks(square, occupied) & (self.pieces(Piece::Bishop) | queens)
    }

    /// The side to move's right to castle this way, with an empty path. Whether
    /// the king passes through check is the move generator's business.
    pub fn may_castle(&self, castle: &Castle) -> bool {
        self.castling & castle.right != 0
            && self.occupied() & BETWEEN[castle.king.0][castle.rook.0] == 0
    }

    /// Adds or removes a piece everywhere but `board`.
    fn toggle(&mut self, color: Color, piece: Piece, square: Square) {
        self.by_piece[piece as usize] ^= 1 << square;
        self.by_color[color as usize] ^= 1 << square;
        self.hash ^= KEYS.pieces[color as usize][piece as usize][square];
    }

    fn relocate(&mut self, color: Color, piece: Piece, from: Square, to: Square) {
        self.toggle(color, piece, from);
        self.toggle(color, piece, to);
        self.board[from] = None;
        self.board[to] = Some(piece);
    }

    /// Records the square if a pawn of the side to move can capture there.
    fn set_en_passant(&mut self, square: Square) {
        let capturers = PAWN_ATTACKS[!self.side as usize][square];
        if capturers & self.of(self.side, Piece::Pawn) != 0 {
            self.en_passant = Some(square);
            self.hash ^= KEYS.en_passant_file[square % 8];
        }
    }

    /// The hash from scratch. `make` keeps `hash` equal to this.
    pub fn full_hash(&self) -> u64 {
        let mut hash = KEYS.castling[self.castling as usize];
        for (square, piece) in self.board.iter().enumerate() {
            if let Some(piece) = piece {
                let color = (self.color(Color::Black) >> square & 1) as usize;
                hash ^= KEYS.pieces[color][*piece as usize][square];
            }
        }
        if self.side == Color::Black {
            hash ^= KEYS.black_to_move;
        }
        self.en_passant.map_or(hash, |square| hash ^ KEYS.en_passant_file[square % 8])
    }

    /// Plays a legal move.
    pub fn make(&mut self, played: Move) -> Undo {
        let (us, from, to) = (self.side, played.from(), played.to());
        let piece = self.board[from].expect("a move starts on a piece");
        // An en passant capture takes the pawn beside the one that moves.
        let target = if played.is_en_passant() { from / 8 * 8 + to % 8 } else { to };
        let undo = Undo {
            captured: self.board[target],
            castling: self.castling,
            en_passant: self.en_passant.take(),
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
        };
        if let Some(square) = undo.en_passant {
            self.hash ^= KEYS.en_passant_file[square % 8];
        }
        self.halfmove_clock += 1;
        if piece == Piece::Pawn || undo.captured.is_some() {
            self.halfmove_clock = 0;
        }

        if let Some(captured) = undo.captured {
            self.toggle(!us, captured, target);
            self.board[target] = None;
        }
        self.relocate(us, piece, from, to);
        if let Some(promoted) = played.promoted_to() {
            self.toggle(us, Piece::Pawn, to);
            self.toggle(us, promoted, to);
            self.board[to] = Some(promoted);
        } else if played.is_castling() {
            let (rook_from, rook_to) = rook_path(to);
            self.relocate(us, Piece::Rook, rook_from, rook_to);
        }

        self.hash ^= KEYS.castling[self.castling as usize];
        self.castling &= RIGHTS_KEPT[from] & RIGHTS_KEPT[to];
        self.hash ^= KEYS.castling[self.castling as usize];
        self.fullmove += us as u32;
        self.side = !us;
        self.hash ^= KEYS.black_to_move;
        if piece == Piece::Pawn && from.abs_diff(to) == 16 {
            self.set_en_passant((from + to) / 2);
        }
        undo
    }

    /// Takes back `played`, which must be the last move made.
    pub fn unmake(&mut self, played: Move, undo: Undo) {
        self.side = !self.side;
        let (us, from, to) = (self.side, played.from(), played.to());
        self.fullmove -= us as u32;
        if let Some(promoted) = played.promoted_to() {
            self.toggle(us, promoted, to);
            self.toggle(us, Piece::Pawn, to);
            self.board[to] = Some(Piece::Pawn);
        } else if played.is_castling() {
            let (rook_from, rook_to) = rook_path(to);
            self.relocate(us, Piece::Rook, rook_to, rook_from);
        }
        let piece = self.board[to].expect("the moved piece is still there");
        self.relocate(us, piece, to, from);
        if let Some(captured) = undo.captured {
            let target = if played.is_en_passant() { from / 8 * 8 + to % 8 } else { to };
            self.toggle(!us, captured, target);
            self.board[target] = Some(captured);
        }
        self.castling = undo.castling;
        self.en_passant = undo.en_passant;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
    }

    /// Lets the other side move twice. For the search only: not legal chess.
    pub fn pass(&mut self) -> Undo {
        let undo = Undo {
            captured: None,
            castling: self.castling,
            en_passant: self.en_passant.take(),
            halfmove_clock: self.halfmove_clock,
            hash: self.hash,
        };
        if let Some(square) = undo.en_passant {
            self.hash ^= KEYS.en_passant_file[square % 8];
        }
        self.halfmove_clock = 0; // Nothing before a pass can be repeated after it.
        self.side = !self.side;
        self.hash ^= KEYS.black_to_move;
        undo
    }

    pub fn unpass(&mut self, undo: Undo) {
        self.side = !self.side;
        self.en_passant = undo.en_passant;
        self.halfmove_clock = undo.halfmove_clock;
        self.hash = undo.hash;
    }
}

/// The rook's half of the castling move that lands the king on `king_to`.
fn rook_path(king_to: Square) -> (Square, Square) {
    let castle = CASTLES.iter().find(|castle| castle.king.1 == king_to);
    castle.expect("a castling move ends on a castling square").rook
}

fn parse_square(name: &str) -> Result<Square, String> {
    match name.as_bytes() {
        [file @ b'a'..=b'h', rank @ b'1'..=b'8'] => {
            Ok((rank - b'1') as Square * 8 + (file - b'a') as Square)
        }
        _ => Err(format!("bad square {name:?}")),
    }
}
