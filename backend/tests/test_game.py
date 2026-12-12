"""Integration and rule tests for BlackjackGame."""

import pytest

from app.engine import (
    BlackjackGame,
    Card,
    DealMode,
    Deck,
    EmptyDeckError,
    GameConfig,
    GamePhase,
    GameStateError,
    HandOutcome,
    InvalidActionError,
    InvalidBetError,
    InvalidPlayerError,
    PlayerAction,
    Rank,
    Suit,
)


def c(rank: Rank, suit: Suit = Suit.SPADES) -> Card:
    return Card(rank=rank, suit=suit)


def test_new_game_deals_initial_hands_and_keeps_dealer_hole_hidden() -> None:
    # Deal order: P1-1, D-1, P1-2, D-2
    deck = Deck(cards=[
        c(Rank.TEN),
        c(Rank.SIX),
        c(Rank.SEVEN),
        c(Rank.NINE),
    ])
    game = BlackjackGame(deck=deck)
    assert game.phase == GamePhase.NOT_STARTED

    game.start_round(bet := 50.0)
    state = game.get_public_state()

    assert state.phase == GamePhase.PLAYER_TURN
    assert state.active_player_id == "player_1"
    assert state.active_hand_index == 0
    assert state.deck_remaining == 0

    player_hand = state.players[0].hands[0]
    assert player_hand.bet == bet
    assert len(player_hand.cards) == 2
    assert player_hand.total == 17

    assert len(state.dealer.cards) == 2
    assert state.dealer.cards[0].hidden is False
    assert state.dealer.cards[0].rank == Rank.SIX
    assert state.dealer.cards[1].hidden is True
    assert state.dealer.cards[1].rank is None
    assert state.dealer.total is None


def test_hit_and_stand_flow_leads_to_dealer_turn_and_win() -> None:
    # P1: 6 + 5 (11), hits 9 -> 20, stands.
    # Dealer: 10 + 6 (16), hits 2 -> 18, stands. Player wins 1:1.
    deck = Deck(cards=[
        c(Rank.SIX),
        c(Rank.TEN),
        c(Rank.FIVE),
        c(Rank.SIX, Suit.HEARTS),
        c(Rank.NINE),
        c(Rank.TWO),
    ])
    game = BlackjackGame(deck=deck)
    game.start_round(100.0)

    game.hit()
    mid_state = game.get_public_state()
    assert mid_state.phase == GamePhase.PLAYER_TURN
    assert mid_state.players[0].hands[0].total == 20

    game.stand()
    final_state = game.get_public_state()
    assert final_state.phase == GamePhase.SETTLED
    assert final_state.dealer.hole_card_revealed is True
    assert final_state.dealer.total == 18

    settlement = final_state.players[0].hands[0].settlement
    assert settlement is not None
    assert settlement.outcome == HandOutcome.WIN
    assert settlement.bet == 100.0
    assert settlement.payout == 200.0
    assert settlement.net_profit == 100.0


def test_double_down_doubles_bet_draws_exactly_one_card_and_ends_hand() -> None:
    # P1: 5 + 6 = 11 -> Double Down draws 9 -> 20, auto-advances to dealer.
    # Dealer: 10 + 8 = 18 -> stands. Player wins 200 net (400 payout on 200 bet).
    deck = Deck(cards=[
        c(Rank.FIVE),
        c(Rank.TEN),
        c(Rank.SIX),
        c(Rank.EIGHT),
        c(Rank.NINE),
        c(Rank.KING),  # Must not be drawn
    ])
    game = BlackjackGame(deck=deck)
    game.start_round(100.0)

    game.double_down()
    state = game.get_public_state()

    assert state.phase == GamePhase.SETTLED
    hand_view = state.players[0].hands[0]
    assert hand_view.is_doubled is True
    assert hand_view.bet == 200.0
    assert len(hand_view.cards) == 3
    assert hand_view.total == 20
    assert state.deck_remaining == 1

    assert hand_view.settlement is not None
    assert hand_view.settlement.outcome == HandOutcome.WIN
    assert hand_view.settlement.payout == 400.0
    assert hand_view.settlement.net_profit == 200.0


def test_double_down_rejected_after_hit() -> None:
    deck = Deck(cards=[
        c(Rank.THREE),
        c(Rank.TEN),
        c(Rank.FOUR),
        c(Rank.EIGHT),
        c(Rank.TWO),
    ])
    game = BlackjackGame(deck=deck)
    game.start_round(50.0)
    game.hit()

    with pytest.raises(InvalidActionError):
        game.double_down()


def test_split_creates_two_independent_hands_and_waits_for_both_before_dealer() -> None:
    # P1: 8S + 8H -> Split draws 10S (hand 0 = 18) and 3C (hand 1 = 11).
    # Player stands hand 0 (18), hits hand 1 with 9D (20) and stands.
    # Dealer: 7S + 10H (17) stands. Both hands win.
    deck = Deck(cards=[
        c(Rank.EIGHT, Suit.SPADES),
        c(Rank.SEVEN, Suit.SPADES),
        c(Rank.EIGHT, Suit.HEARTS),
        c(Rank.TEN, Suit.HEARTS),
        c(Rank.TEN, Suit.SPADES),   # Split hand 0 second card -> 18
        c(Rank.THREE, Suit.CLUBS),  # Split hand 1 second card -> 11
        c(Rank.NINE, Suit.DIAMONDS),  # Hit on hand 1 -> 20
        c(Rank.KING, Suit.CLUBS),   # Should remain untouched
    ])
    game = BlackjackGame(deck=deck)
    game.start_round(25.0)
    game.split()

    after_split = game.get_public_state()
    assert after_split.phase == GamePhase.PLAYER_TURN
    assert after_split.active_hand_index == 0
    assert len(after_split.players[0].hands) == 2
    assert after_split.players[0].hands[0].total == 18
    assert after_split.players[0].hands[1].total == 11
    assert after_split.dealer.hole_card_revealed is False

    # Stand on hand 0 -> moves to hand 1, dealer still waiting.
    game.stand()
    mid_state = game.get_public_state()
    assert mid_state.phase == GamePhase.PLAYER_TURN
    assert mid_state.active_hand_index == 1
    assert mid_state.dealer.hole_card_revealed is False

    # Hit hand 1 -> 20, then Stand -> dealer plays and settles both hands.
    game.hit()
    game.stand()
    final_state = game.get_public_state()
    assert final_state.phase == GamePhase.SETTLED
    assert final_state.players[0].hands[0].settlement is not None
    assert final_state.players[0].hands[0].settlement.outcome == HandOutcome.WIN
    assert final_state.players[0].hands[1].settlement is not None
    assert final_state.players[0].hands[1].settlement.outcome == HandOutcome.WIN
    assert final_state.deck_remaining == 1


def test_split_rejects_resplit_and_non_pair() -> None:
    # Non-pair 10 + 9 rejected
    deck_non_pair = Deck(cards=[
        c(Rank.TEN),
        c(Rank.SIX),
        c(Rank.NINE),
        c(Rank.SEVEN),
    ])
    game1 = BlackjackGame(deck=deck_non_pair)
    game1.start_round(10.0)
    with pytest.raises(InvalidActionError):
        game1.split()

    # Resplit rejected even if split hand receives another 8
    deck_resplit = Deck(cards=[
        c(Rank.EIGHT, Suit.SPADES),
        c(Rank.SIX),
        c(Rank.EIGHT, Suit.HEARTS),
        c(Rank.TEN),
        c(Rank.EIGHT, Suit.CLUBS),    # Hand 0 gets another 8
        c(Rank.FIVE, Suit.DIAMONDS),  # Hand 1 gets 5
    ])
    game2 = BlackjackGame(deck=deck_resplit)
    game2.start_round(10.0)
    game2.split()
    with pytest.raises(InvalidActionError):
        game2.split()


def test_split_aces_receive_one_card_only_and_21_is_not_natural_blackjack() -> None:
    # P1 splits A + A, receives K (21, non-natural) and 8 (19).
    # Both split Ace hands must finish immediately (no hit/double allowed).
    # Dealer has 7 + 7 + 7 = 21 (3 cards) -> hand 0 PUSHes, hand 1 LOSSes.
    deck = Deck(cards=[
        c(Rank.ACE, Suit.SPADES),
        c(Rank.SEVEN, Suit.SPADES),
        c(Rank.ACE, Suit.HEARTS),
        c(Rank.SEVEN, Suit.HEARTS),
        c(Rank.KING, Suit.CLUBS),     # Hand 0 -> A + K = 21 (not natural)
        c(Rank.EIGHT, Suit.DIAMONDS), # Hand 1 -> A + 8 = 19
        c(Rank.SEVEN, Suit.CLUBS),    # Dealer hits 14 -> 21
    ])
    game = BlackjackGame(deck=deck)
    game.start_round(100.0)
    game.split()

    state = game.get_public_state()
    assert state.phase == GamePhase.SETTLED

    h0, h1 = state.players[0].hands
    assert h0.total == 21
    assert h0.is_natural_blackjack is False
    assert h0.settlement is not None
    assert h0.settlement.outcome == HandOutcome.PUSH
    assert h0.settlement.payout == 100.0

    assert h1.total == 19
    assert h1.settlement is not None
    assert h1.settlement.outcome == HandOutcome.LOSS

    # Also verify split A+10 beats dealer 18 with 1:1 WIN (not 3:2 NATURAL_BLACKJACK)
    deck_win = Deck(cards=[
        c(Rank.ACE, Suit.SPADES),
        c(Rank.TEN, Suit.SPADES),
        c(Rank.ACE, Suit.HEARTS),
        c(Rank.EIGHT, Suit.HEARTS),
        c(Rank.QUEEN, Suit.CLUBS),    # Hand 0 -> 21 (non-natural)
        c(Rank.SEVEN, Suit.DIAMONDS), # Hand 1 -> 18
    ])
    game_win = BlackjackGame(deck=deck_win)
    game_win.start_round(100.0)
    game_win.split()

    win_state = game_win.get_public_state()
    assert win_state.phase == GamePhase.SETTLED
    s0 = win_state.players[0].hands[0].settlement
    s1 = win_state.players[0].hands[1].settlement
    assert s0 is not None and s0.outcome == HandOutcome.WIN and s0.payout == 200.0
    assert s1 is not None and s1.outcome == HandOutcome.PUSH and s1.payout == 100.0


def test_cannot_act_after_stand_bust_or_game_settled() -> None:
    # Bust prevents further actions and settles immediately
    deck_bust = Deck(cards=[
        c(Rank.TEN),
        c(Rank.NINE),
        c(Rank.SIX),
        c(Rank.EIGHT),
        c(Rank.KING),  # Hit -> 26 Bust
    ])
    game = BlackjackGame(deck=deck_bust)
    game.start_round(50.0)
    game.hit()

    state = game.get_public_state()
    assert state.phase == GamePhase.SETTLED
    assert state.players[0].hands[0].is_bust is True
    assert state.players[0].hands[0].settlement is not None
    assert state.players[0].hands[0].settlement.outcome == HandOutcome.BUST

    with pytest.raises(GameStateError):
        game.hit()
    with pytest.raises(GameStateError):
        game.stand()

    # In multi-player, standing on player_1 advances turn so player_1 cannot hit afterward
    deck_mp = Deck(cards=[
        c(Rank.TEN, Suit.SPADES),
        c(Rank.NINE, Suit.SPADES),
        c(Rank.SIX, Suit.SPADES),
        c(Rank.EIGHT, Suit.SPADES),
        c(Rank.SEVEN, Suit.HEARTS),
        c(Rank.EIGHT, Suit.CLUBS),
    ])
    mp_game = BlackjackGame(player_ids=["p1", "p2"], deck=deck_mp)
    mp_game.start_round(20.0)
    mp_game.stand(player_id="p1")
    with pytest.raises(InvalidActionError):
        mp_game.hit(player_id="p1")


def test_natural_blackjack_payout_and_dealer_natural_push() -> None:
    # Player Natural Blackjack vs Dealer 18 -> 3:2 payout
    deck_bj = Deck(cards=[
        c(Rank.ACE),
        c(Rank.TEN, Suit.HEARTS),
        c(Rank.KING),
        c(Rank.EIGHT),
    ])
    game = BlackjackGame(deck=deck_bj)
    game.start_round(100.0)

    state = game.get_public_state()
    assert state.phase == GamePhase.SETTLED
    assert state.dealer.hole_card_revealed is True
    settlement = state.players[0].hands[0].settlement
    assert settlement is not None
    assert settlement.outcome == HandOutcome.NATURAL_BLACKJACK
    assert settlement.payout == 250.0
    assert settlement.net_profit == 150.0

    # Both Natural Blackjack -> Push
    deck_both_bj = Deck(cards=[
        c(Rank.ACE, Suit.SPADES),
        c(Rank.ACE, Suit.HEARTS),
        c(Rank.QUEEN, Suit.SPADES),
        c(Rank.KING, Suit.HEARTS),
    ])
    game_push = BlackjackGame(deck=deck_both_bj)
    game_push.start_round(100.0)

    push_state = game_push.get_public_state()
    assert push_state.phase == GamePhase.SETTLED
    push_settlement = push_state.players[0].hands[0].settlement
    assert push_settlement is not None
    assert push_settlement.outcome == HandOutcome.PUSH
    assert push_settlement.payout == 100.0
    assert push_settlement.net_profit == 0.0


def test_dealer_natural_blackjack_beats_player_non_natural_21() -> None:
    # Player splits 10+10? No, let's test peek=False or player 3-card 21 vs dealer Natural BJ
    # With peek=False, player hits to 21 (3 cards), dealer reveals Natural BJ and beats player's 21.
    deck = Deck(cards=[
        c(Rank.SEVEN),
        c(Rank.ACE, Suit.HEARTS),
        c(Rank.SEVEN, Suit.CLUBS),
        c(Rank.KING, Suit.HEARTS),
        c(Rank.SEVEN, Suit.DIAMONDS),  # Player 3-card 21
    ])
    config = GameConfig(dealer_peek_for_blackjack=False)
    game = BlackjackGame(deck=deck, config=config)
    game.start_round(100.0)
    game.hit()  # Reaches 21 -> auto-advances to dealer

    state = game.get_public_state()
    assert state.phase == GamePhase.SETTLED
    assert state.players[0].hands[0].total == 21
    assert state.players[0].hands[0].is_natural_blackjack is False
    assert state.dealer.is_natural_blackjack is True
    settlement = state.players[0].hands[0].settlement
    assert settlement is not None
    assert settlement.outcome == HandOutcome.LOSS
    assert settlement.payout == 0.0


def test_dealer_waits_for_all_players_before_playing() -> None:
    deck = Deck(cards=[
        c(Rank.NINE, Suit.SPADES),   # p1-1
        c(Rank.EIGHT, Suit.SPADES),  # p2-1
        c(Rank.SIX, Suit.SPADES),    # d-1
        c(Rank.EIGHT, Suit.HEARTS),  # p1-2 -> 17
        c(Rank.NINE, Suit.HEARTS),   # p2-2 -> 17
        c(Rank.NINE, Suit.CLUBS),    # d-2 -> 15
        c(Rank.FIVE, Suit.DIAMONDS), # dealer hit -> 20
    ])
    game = BlackjackGame(player_ids=["alice", "bob"], deck=deck)
    game.start_round({"alice": 50.0, "bob": 100.0})

    game.stand(player_id="alice")
    mid = game.get_public_state()
    assert mid.phase == GamePhase.PLAYER_TURN
    assert mid.active_player_id == "bob"
    assert mid.dealer.hole_card_revealed is False
    assert mid.dealer.total is None

    game.stand(player_id="bob")
    end = game.get_public_state()
    assert end.phase == GamePhase.SETTLED
    assert end.dealer.hole_card_revealed is True
    assert end.dealer.total == 20


def test_face_up_and_face_down_privacy_rules() -> None:
    cards = [
        c(Rank.TEN, Suit.SPADES),    # alice-1
        c(Rank.NINE, Suit.SPADES),   # bob-1
        c(Rank.ACE, Suit.SPADES),    # dealer-1 (upcard)
        c(Rank.EIGHT, Suit.HEARTS),  # alice-2
        c(Rank.SEVEN, Suit.HEARTS),  # bob-2
        c(Rank.FIVE, Suit.CLUBS),    # dealer-2 (hole)
    ]

    # Face-up mode: everyone sees player cards, dealer hole card stays hidden
    face_up_game = BlackjackGame(
        player_ids=["alice", "bob"],
        deck=Deck(cards=list(cards)),
        config=GameConfig(deal_mode=DealMode.FACE_UP),
    )
    face_up_game.start_round(50.0)
    public_view = face_up_game.get_public_state(viewer_id=None)
    assert public_view.players[0].hands[0].cards[0].hidden is False
    assert public_view.players[0].hands[0].cards[0].rank == Rank.TEN
    assert public_view.players[1].hands[0].cards[0].hidden is False
    assert public_view.players[1].hands[0].cards[0].rank == Rank.NINE
    assert public_view.dealer.cards[0].hidden is False
    assert public_view.dealer.cards[1].hidden is True
    assert public_view.dealer.cards[1].rank is None

    # Face-down mode: Alice sees only Alice's cards; Bob's and dealer's hole are masked
    face_down_game = BlackjackGame(
        player_ids=["alice", "bob"],
        deck=Deck(cards=list(cards)),
        config=GameConfig(deal_mode=DealMode.FACE_DOWN),
    )
    face_down_game.start_round(50.0)

    alice_view = face_down_game.get_public_state(viewer_id="alice")
    assert alice_view.players[0].player_id == "alice"
    assert alice_view.players[0].hands[0].total == 18
    assert all(cv.hidden is False and cv.rank is not None for cv in alice_view.players[0].hands[0].cards)

    # Bob's cards MUST be completely absent from Alice's view
    bob_hand_in_alice_view = alice_view.players[1].hands[0]
    assert bob_hand_in_alice_view.total is None
    assert bob_hand_in_alice_view.is_soft is None
    assert all(
        cv.hidden is True and cv.rank is None and cv.suit is None
        for cv in bob_hand_in_alice_view.cards
    )
    # Dealer hole card also hidden
    assert alice_view.dealer.cards[1].hidden is True
    assert alice_view.dealer.cards[1].rank is None

    # Anonymous viewer in Face-down mode sees NO player cards
    anon_view = face_down_game.get_public_state(viewer_id=None)
    for player_view in anon_view.players:
        for hand_view in player_view.hands:
            assert hand_view.total is None
            assert all(cv.hidden is True and cv.rank is None for cv in hand_view.cards)


def test_edge_cases_invalid_inputs_and_deck_exhaustion() -> None:
    with pytest.raises(InvalidPlayerError):
        BlackjackGame(player_ids=[])
    with pytest.raises(InvalidPlayerError):
        BlackjackGame(player_ids=["p1", "p1"])

    game = BlackjackGame(deck=Deck(cards=[c(Rank.ACE), c(Rank.TWO)]))
    with pytest.raises(InvalidBetError):
        game.start_round(0.0)
    with pytest.raises(InvalidBetError):
        game.start_round(-10.0)

    # Insufficient deck for initial deal leaves game in NOT_STARTED
    with pytest.raises(EmptyDeckError):
        game.start_round(10.0)
    assert game.phase == GamePhase.NOT_STARTED

    # Unknown viewer_id rejected
    with pytest.raises(InvalidPlayerError):
        game.get_public_state(viewer_id="stranger")


def test_double_down_bust_and_push_outcomes() -> None:
    # Double Down bust loses doubled wager
    deck_bust = Deck(cards=[
        c(Rank.TEN),
        c(Rank.NINE),
        c(Rank.SIX),
        c(Rank.EIGHT),
        c(Rank.KING),  # 26 Bust
    ])
    game_bust = BlackjackGame(deck=deck_bust)
    game_bust.start_round(50.0)
    game_bust.double_down()

    s_bust = game_bust.get_public_state().players[0].hands[0].settlement
    assert s_bust is not None
    assert s_bust.outcome == HandOutcome.BUST
    assert s_bust.bet == 100.0
    assert s_bust.payout == 0.0
    assert s_bust.net_profit == -100.0

    # Double Down push refunds doubled wager
    deck_push = Deck(cards=[
        c(Rank.FIVE),
        c(Rank.TEN),
        c(Rank.SIX),
        c(Rank.NINE),
        c(Rank.EIGHT),  # 19 vs Dealer 19
    ])
    game_push = BlackjackGame(deck=deck_push)
    game_push.start_round(50.0)
    game_push.double_down()

    s_push = game_push.get_public_state().players[0].hands[0].settlement
    assert s_push is not None
    assert s_push.outcome == HandOutcome.PUSH
    assert s_push.bet == 100.0
    assert s_push.payout == 100.0
    assert s_push.net_profit == 0.0


def test_split_ten_value_pairs_and_double_after_split() -> None:
    # K + Q allowed when split_by_value=True (default), disallowed when False
    cards = [
        c(Rank.KING, Suit.SPADES),
        c(Rank.SEVEN, Suit.SPADES),
        c(Rank.QUEEN, Suit.HEARTS),
        c(Rank.TEN, Suit.HEARTS),
        c(Rank.SIX, Suit.CLUBS),    # Hand 0 -> K + 6 = 16
        c(Rank.ACE, Suit.DIAMONDS), # Hand 1 -> Q + A = 21 (non-natural)
        c(Rank.FIVE, Suit.SPADES),  # Double Down on Hand 0 -> 21
    ]
    game_allowed = BlackjackGame(deck=Deck(cards=list(cards)))
    game_allowed.start_round(50.0)
    game_allowed.split()
    game_allowed.double_down()  # Hand 0 doubles to 21; Hand 1 is already 21 -> settles

    state = game_allowed.get_public_state()
    assert state.phase == GamePhase.SETTLED
    assert state.players[0].hands[0].total == 21
    assert state.players[0].hands[0].bet == 100.0
    assert state.players[0].hands[0].settlement is not None
    assert state.players[0].hands[0].settlement.outcome == HandOutcome.WIN
    assert state.players[0].hands[1].is_natural_blackjack is False
    assert state.players[0].hands[1].settlement is not None
    assert state.players[0].hands[1].settlement.outcome == HandOutcome.WIN
    assert state.players[0].hands[1].settlement.payout == 100.0

    game_strict = BlackjackGame(
        deck=Deck(cards=list(cards)),
        config=GameConfig(split_by_value=False),
    )
    game_strict.start_round(50.0)
    with pytest.raises(InvalidActionError):
        game_strict.split()


def test_serialized_public_state_never_leaks_hidden_card_fields() -> None:
    deck = Deck(cards=[
        c(Rank.ACE, Suit.SPADES),
        c(Rank.NINE, Suit.SPADES),
        c(Rank.SEVEN, Suit.HEARTS),
        c(Rank.FOUR, Suit.HEARTS),
        c(Rank.TEN, Suit.CLUBS),
        c(Rank.KING, Suit.DIAMONDS),
    ])
    game = BlackjackGame(
        player_ids=["alice", "bob"],
        deck=deck,
        config=GameConfig(deal_mode=DealMode.FACE_DOWN),
    )
    game.start_round(25.0)
    payload = game.get_public_state(viewer_id="alice").to_dict()

    bob_cards = payload["players"][1]["hands"][0]["cards"]  # type: ignore[index]
    assert bob_cards == [{"hidden": True}, {"hidden": True}]
    dealer_cards = payload["dealer"]["cards"]  # type: ignore[index]
    assert dealer_cards[1] == {"hidden": True}


def test_multiple_rounds_deplete_single_deck_without_auto_refill() -> None:
    # 6 cards = 1 full 4-card round + 2 cards left (not enough for round 2)
    deck = Deck(cards=[
        c(Rank.TEN, Suit.SPADES),
        c(Rank.TEN, Suit.HEARTS),
        c(Rank.NINE, Suit.SPADES),
        c(Rank.EIGHT, Suit.HEARTS),
        c(Rank.TWO, Suit.CLUBS),
        c(Rank.THREE, Suit.CLUBS),
    ])
    game = BlackjackGame(deck=deck)
    game.start_round(10.0)
    game.stand()
    assert game.phase == GamePhase.SETTLED

    with pytest.raises(EmptyDeckError):
        game.start_round(10.0)

