import chess
import pytest

from dfrc_analysis.positions.positions import (
    N_FRC,
    build_dfrc_board,
    chess960_to_dfrc_uid,
    dfrc_to_chess960_uids,
    get_chess960_position,
    get_scharnagl_number,
    is_valid_chess960_position,
)

ROOKS_PER_SIDE = 2


def test_generate_all_positions():
    # Test that we generate 960 unique positions
    positions = [get_chess960_position(i) for i in range(960)]

    # Check we have exactly 960 unique positions
    assert len(positions) == 960
    assert len(set(positions)) == 960

    # Check all positions are valid Chess960 positions
    assert all(is_valid_chess960_position(pos) for pos in positions)


def test_bijective_mapping():
    # Test that converting number->position->number gives the same number
    for original_number in range(960):
        position = get_chess960_position(original_number)
        recovered_number = get_scharnagl_number(position)
        assert original_number == recovered_number, (
            f"Number {original_number} converted to position {position} "
            f"but converted back to {recovered_number}"
        )


def test_invalid_scharnagl_numbers():
    # Test that invalid numbers raise ValueError
    with pytest.raises(ValueError):
        get_chess960_position(-1)

    with pytest.raises(ValueError):
        get_chess960_position(960)


def test_dfrc_uid_conversion():
    n = 960
    seen_uids = set()

    for white_id in range(n):
        for black_id in range(n):
            uid = chess960_to_dfrc_uid(white_id, black_id)
            assert uid not in seen_uids, f"UID {uid} was already generated"
            seen_uids.add(uid)

            recovered_white_id, recovered_black_id = dfrc_to_chess960_uids(uid)
            assert recovered_white_id == white_id and recovered_black_id == black_id, (
                f"Conversion mismatch: ({white_id}, {black_id}) generated UID {uid} "
                f"but converted back to ({recovered_white_id}, {recovered_black_id})"
            )

    # Ensure we have 960 * 960 unique UIDs
    assert len(seen_uids) == n * n, (
        f"Expected {n * n} unique UIDs, found {len(seen_uids)}"
    )


def test_every_dfrc_board_has_all_four_castling_rights() -> None:
    for white in range(N_FRC):
        black = (white * 7 + 3) % N_FRC
        board = build_dfrc_board(white, black)
        assert board.is_valid(), board.fen()
        white_rooks = chess.SquareSet(board.castling_rights & chess.BB_RANK_1)
        black_rooks = chess.SquareSet(board.castling_rights & chess.BB_RANK_8)
        assert len(white_rooks) == len(black_rooks) == ROOKS_PER_SIDE, board.fen()


@pytest.mark.parametrize("dfrc_id", [518, 497722, 123988])
def test_castling_is_legal_once_the_path_is_clear(dfrc_id: int) -> None:
    board = build_dfrc_board(*dfrc_to_chess960_uids(dfrc_id))
    for square in chess.SquareSet(chess.BB_RANK_1):
        piece = board.piece_at(square)
        if piece and piece.piece_type not in (chess.KING, chess.ROOK):
            board.remove_piece_at(square)
    castles = {board.san(m) for m in board.legal_moves if board.is_castling(m)}
    assert castles == {"O-O", "O-O-O"}
